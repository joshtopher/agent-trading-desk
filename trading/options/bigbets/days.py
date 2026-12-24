"""The table a Big bets strategy sees for each stock: one row per day, as known at 10:00 AM.
The backtest and the live program build it here, the same way."""

from __future__ import annotations

import base64
import json

import numpy as np
import pandas as pd
from sandbox import run_untrusted

from trading.core.checks import EvalResult, lookahead_patterns
from trading.options.bigbets.strategies.interface import (
    ALLOWED_IMPORTS,
    DAY_COLUMNS,
    LOOKBACK_DAYS,
    ContractError,
    read_settings,
)
from trading.options.engine.market import IV_RANK_DAYS, IV_RANK_MIN, MARKET, OPEN

TIMEOUT_S = 60
CUTS = (0.3, 0.5, 0.7, 0.9)
MEMORY_ROWS = 5  # newest days that must match when a strategy sees only LOOKBACK_DAYS of them

DRIVER = """
import base64, json
import numpy as np
import pandas as pd

def main(module, text):
    payload = json.loads(text)
    out = {}
    for name, table in payload["tables"].items():
        raw = np.frombuffer(base64.b64decode(table["values"]), dtype="<f8")
        index = pd.DatetimeIndex(np.array(table["index"], dtype="datetime64[ns]"), name="date")
        days = pd.DataFrame(raw.reshape(len(index), -1).copy(), index=index,
                            columns=payload["columns"])
        found = module.score(days)
        if not isinstance(found, pd.Series) or not found.index.equals(index):
            raise ValueError("score must return a pandas Series with the same index as days")
        values = pd.to_numeric(found, errors="coerce").to_numpy(dtype="<f8", na_value=np.nan)
        values = np.where(np.isfinite(values), values, np.nan)
        out[name] = base64.b64encode(values.astype("<f8").tobytes()).decode()
    return json.dumps(out)
"""


def half_hours(minutes: pd.DataFrame) -> pd.DataFrame:
    """Minute prices as half-hour ones."""
    how = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    return minutes.resample("30min").agg(how).dropna(subset=["open"])


def day_tables(half: dict[str, pd.DataFrame], iv: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """{stock: its table} from half-hour prices. Everything in a day's row was known at 10:00."""
    plain = {symbol: _one(table) for symbol, table in half.items()}
    market = plain[MARKET]
    out = {}
    for symbol, table in plain.items():
        same = market.reindex(table.index)
        table["mkt_price"] = same["price"]
        table["mkt_open"] = same["open"]
        table["mkt_prev_close"] = same["prev_close"]
        known = iv[symbol] if symbol in iv else pd.Series(np.nan, index=table.index)
        days = known.index.union(table.index)
        rank = known.rolling(IV_RANK_DAYS, min_periods=IV_RANK_MIN).rank(pct=True)
        # Yesterday's value: today's is only known after the close.
        table["iv"] = known.reindex(days).ffill().shift(1).reindex(table.index)
        table["iv_rank"] = rank.reindex(days).ffill().shift(1).reindex(table.index)
        out[symbol] = table[list(DAY_COLUMNS)]
    return out


def _one(half: pd.DataFrame) -> pd.DataFrame:
    day = half.index.normalize()
    first = half[half.index - day == OPEN]
    first = first.set_index(first.index.normalize())
    whole = half.groupby(day).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    table = first.rename(columns={"close": "price"})[["open", "high", "low", "price", "volume"]]
    before = whole.shift(1).add_prefix("prev_")
    table = table.join(before)
    table.index.name = "date"
    return table


def run_scores(source: str, tables: dict[str, pd.DataFrame]):
    """Run the strategy in the sandbox. Returns (scores per table, failure)."""
    payload = {
        "columns": list(DAY_COLUMNS),
        "tables": {
            name: {
                "index": [d.strftime("%Y-%m-%d") for d in t.index],
                "values": base64.b64encode(t.to_numpy(dtype="<f8").tobytes()).decode(),
            }
            for name, t in tables.items()
        },
    }
    result = run_untrusted(
        source,
        DRIVER,
        json.dumps(payload),
        allowed_imports=ALLOWED_IMPORTS,
        timeout_s=TIMEOUT_S,
    )
    if result.violations:
        return {}, EvalResult(False, "static", "failed the static check", result.violations)
    if not result.ok:
        return {}, EvalResult(False, "sandbox", result.error or "sandbox run failed")
    raw = json.loads(result.output)
    return {
        name: pd.Series(np.frombuffer(base64.b64decode(raw[name]), dtype="<f8"), index=t.index)
        for name, t in tables.items()
    }, None


def evaluate(source: str, tables: dict[str, pd.DataFrame]) -> EvalResult:
    """Check a strategy follows the contract and can't see the future, and return its scores."""
    peeks = lookahead_patterns(source)
    if peeks:
        return EvalResult(False, "lookahead", "reads future data", peeks)
    try:
        read_settings(source)
    except SyntaxError as err:
        return EvalResult(False, "static", f"syntax error on line {err.lineno}")
    except ContractError as err:
        return EvalResult(False, "contract", str(err))
    scores, failure = run_scores(source, tables)
    if failure:
        return failure
    return _check_time(source, tables, scores) or EvalResult(True, "passed", positions=scores)


def _check_time(source, tables, scores) -> EvalResult | None:
    """Scores up to a day must not change when the days after it do, and the newest ones must
    be the same with only LOOKBACK_DAYS of history."""
    rng = np.random.default_rng(0)
    trials, expected = {}, {}
    for symbol in list(tables)[:3]:
        table = tables[symbol]
        for cut in CUTS:
            at = int(len(table) * cut)
            changed = table.copy()
            shape = changed.iloc[at + 1 :].shape
            changed.iloc[at + 1 :] = changed.iloc[at + 1 :] * rng.uniform(0.7, 1.4, shape)
            trials[f"{symbol} {cut}"] = changed
            expected[f"{symbol} {cut}"] = scores[symbol].iloc[: at + 1]
        trials[f"{symbol} memory"] = table.iloc[-(LOOKBACK_DAYS + MEMORY_ROWS) :]
        expected[f"{symbol} memory"] = scores[symbol].iloc[-MEMORY_ROWS:]
    got, failure = run_scores(source, trials)
    if failure:
        return failure
    for name, want in expected.items():
        have = got[name].reindex(want.index)
        same = np.isclose(have, want, rtol=1e-6, atol=1e-9, equal_nan=True)
        if not same.all():
            if name.endswith("memory"):
                return EvalResult(
                    False, "contract", f"needs more than {LOOKBACK_DAYS} days of history"
                )
            return EvalResult(False, "lookahead", f"scores before {name} changed with the future")
    return None
