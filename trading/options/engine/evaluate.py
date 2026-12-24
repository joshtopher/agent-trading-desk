"""Run an options strategy safely and check it obeys the contract, can't see the future, and
doesn't need more history than the live program has."""

from __future__ import annotations

import base64
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sandbox import run_untrusted

from trading.core.checks import EvalResult, lookahead_patterns
from trading.options.engine.market import OptionsMarket
from trading.options.strategies.interface import (
    ALLOWED_IMPORTS,
    BAR_COLUMNS,
    LOOKBACK_DAYS,
    ContractError,
    Signals,
    read_settings,
    validate_signal,
)

# Trusted code that runs next to the strategy. Tables travel as raw numbers: a stock has about
# 280,000 rows, too slow as text.
DRIVER = """
import base64, json
import numpy as np
import pandas as pd

def main(module, text):
    payload = json.loads(text)
    out = {}
    for key, table in payload["tables"].items():
        raw = np.frombuffer(base64.b64decode(table["values"]), dtype="<f8")
        index = np.frombuffer(base64.b64decode(table["index"]), dtype="<i8")
        bars = pd.DataFrame(
            raw.reshape(len(index), -1).copy(),
            index=pd.DatetimeIndex(index.astype("datetime64[ns]"), name="time"),
            columns=payload["columns"],
        )
        signal = module.generate_signals(bars)
        if not isinstance(signal, pd.Series):
            raise TypeError("generate_signals must return a pandas Series")
        if len(signal) != len(index) or not signal.index.equals(
            pd.DatetimeIndex(index.astype("datetime64[ns]"))
        ):
            raise ValueError("returned Series must use the same index as bars")
        values = signal.to_numpy(dtype="<f8", na_value=np.nan)
        out[key] = base64.b64encode(values.tobytes()).decode()
    return json.dumps(out)
"""

LOOKAHEAD_CUTS = (0.3, 0.5, 0.7, 0.9)
CHECK_DAYS = 60  # recent days used for the peeking check
MEMORY_DAYS = 3  # days that must match when the strategy sees only the live window
MAX_PER_WEEK = 2.0  # positions opened per stock per week, on average
TIMEOUT_S = 90


def pack(bars: pd.DataFrame) -> dict:
    index = bars.index.to_numpy().astype("datetime64[ns]").astype("<i8")
    values = bars[list(BAR_COLUMNS)].to_numpy(dtype="<f8")
    return {
        "index": base64.b64encode(index.tobytes()).decode(),
        "values": base64.b64encode(values.tobytes()).decode(),
    }


def run_tables(source: str, tables: dict[str, dict], timeout_s: float = TIMEOUT_S):
    """Run the strategy on packed tables in the sandbox. Returns (raw signals, failure)."""
    result = run_untrusted(
        source,
        DRIVER,
        json.dumps({"columns": list(BAR_COLUMNS), "tables": tables}),
        allowed_imports=ALLOWED_IMPORTS,
        timeout_s=timeout_s,
    )
    if result.violations:
        return {}, EvalResult(False, "static", "failed the static check", result.violations)
    if not result.ok:
        return {}, EvalResult(False, "sandbox", result.error or "sandbox run failed")
    raw = {
        key: np.frombuffer(base64.b64decode(v), dtype="<f8")
        for key, v in json.loads(result.output).items()
    }
    return raw, None


def change_future(bars: pd.DataFrame, cut: int, mode: str, seed: int = 0) -> pd.DataFrame:
    """The same rows up to `cut`, different ones after it: every move flipped ("mirror"), or a
    random walk ("noise"). A signal at or before `cut` that changes was reading the future."""
    out = bars.copy()
    n = len(out) - cut - 1
    if n <= 0:
        return out
    rng = np.random.default_rng(seed)
    tail = slice(cut + 1, None)
    at = {c: out.columns.get_loc(c) for c in out.columns}
    prices = ("open", "high", "low", "close", "day_open", "prev_close")
    today = out.index.normalize() == out.index[cut].normalize()
    # Today's open, yesterday's close and yesterday's volatility are already known at `cut`.
    later_days = np.flatnonzero(~today & (np.arange(len(out)) > cut))
    known = {"day_open", "prev_close"}
    if mode == "mirror":
        for group in (prices, ("mkt_close",)):
            anchor = float(out["close" if group is prices else "mkt_close"].iloc[cut])
            for c in group:
                rows = later_days if c in known else tail
                out.iloc[rows, at[c]] = anchor * anchor / out.iloc[rows, at[c]]
        high = out.iloc[tail, at["high"]].copy()
        out.iloc[tail, at["high"]] = out.iloc[tail, at["low"]]
        out.iloc[tail, at["low"]] = high
        out.iloc[later_days, at["iv_rank"]] = 1 - out.iloc[later_days, at["iv_rank"]]
    else:
        walk = np.exp(np.cumsum(rng.normal(0, 0.002, n)))
        for c in ("open", "high", "low", "close"):
            out.iloc[tail, at[c]] = float(out["close"].iloc[cut]) * walk
        out.iloc[tail, at["mkt_close"]] = float(out["mkt_close"].iloc[cut]) * np.exp(
            np.cumsum(rng.normal(0, 0.001, n))
        )
        out.iloc[later_days, at["iv_rank"]] = rng.uniform(0, 1, len(later_days))
        out.iloc[later_days, at["iv"]] = rng.uniform(0.1, 0.9, len(later_days))
    out.iloc[tail, at["volume"]] = rng.integers(0, 10**6, n)
    return out


def evaluate_candidate(source: str, market: OptionsMarket) -> EvalResult:
    peeks = lookahead_patterns(source)
    if peeks:
        return EvalResult(False, "lookahead", "reads future data", peeks)
    try:
        structure, days_out = read_settings(source)
    except SyntaxError as err:
        return EvalResult(False, "static", f"syntax error on line {err.lineno}")
    except ContractError as err:
        return EvalResult(False, "contract", str(err))

    symbols = list(market.minutes)
    problem = _check_time(source, market, symbols[0])
    if problem:
        return problem

    def run(symbol):
        raw, failure = run_tables(source, {symbol: market.packed(symbol)})
        return symbol, raw.get(symbol), failure

    signals = {}
    with ThreadPoolExecutor(max(os.cpu_count() or 1, 1)) as pool:
        for symbol, values, failure in pool.map(run, symbols):
            if failure:
                return failure
            series = pd.Series(values, index=market.index)
            try:
                signals[symbol] = validate_signal(series, market.minutes[symbol])
            except ContractError as err:
                return EvalResult(False, "contract", f"{symbol}: {err}")
            signals[symbol][market.index < market.first.get(symbol, market.index[0])] = 0.0

    weeks = max(len(market.days()) / 5, 1)
    opened = sum(int((s.diff().fillna(s) > 0).sum()) for s in signals.values())
    pace = opened / weeks / len(symbols)
    if pace > MAX_PER_WEEK:
        return EvalResult(
            False,
            "contract",
            f"opens {pace:.1f} positions per stock per week; the most allowed is {MAX_PER_WEEK:g}, "
            "since every trade costs 2 to 3% of the option's price",
        )
    return EvalResult(True, "passed", positions=Signals(signals, structure, days_out))


def _check_time(source: str, market: OptionsMarket, symbol: str) -> EvalResult | None:
    """The peeking check, and the check that 20 days of history is enough."""
    index = market.index
    days = market.days()
    recent = days[-min(CHECK_DAYS, len(days)) :]
    bars = market.bars_for(symbol)
    window = bars[index >= recent[0]]
    cuts = [int(len(window) * c) for c in LOOKAHEAD_CUTS]
    tables = {"base": pack(window)}
    for i, cut in enumerate(cuts):
        for mode in ("mirror", "noise"):
            tables[f"{cut}|{mode}"] = pack(change_future(window, cut, mode, i))
    short = None
    if len(days) >= LOOKBACK_DAYS + MEMORY_DAYS + 5:
        start = days[-(LOOKBACK_DAYS + MEMORY_DAYS)]
        short = bars[index >= start]
        tables["short"] = pack(short)
    raw, failure = run_tables(source, tables)
    if failure:
        return failure
    base = raw["base"]
    for cut in cuts:
        for mode in ("mirror", "noise"):
            changed = raw[f"{cut}|{mode}"]
            if not np.array_equal(base[: cut + 1], changed[: cut + 1], equal_nan=True):
                return EvalResult(
                    False,
                    "lookahead",
                    f"an earlier signal changed when only minutes after row {cut} changed",
                )
    if short is not None:
        tail = int((short.index >= days[-MEMORY_DAYS]).sum())
        if not np.array_equal(base[-tail:], raw["short"][-tail:], equal_nan=True):
            return EvalResult(
                False,
                "contract",
                f"signals change when only {LOOKBACK_DAYS} days of history are loaded; use "
                "shorter lookbacks",
            )
    return None
