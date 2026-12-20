"""Run a candidate strategy safely and check it obeys the contract and can't see the future."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sandbox import run_untrusted

from trading.strategies.interface import ALLOWED_IMPORTS, ContractError, validate_positions

DRIVER = """
import io, json
import pandas as pd

def main(module, text):
    payload = json.loads(text)
    out = {}
    for key, csv in payload.items():
        bars = pd.read_csv(io.StringIO(csv), index_col="date", parse_dates=True)
        signals = module.generate_signals(bars.copy())
        if not isinstance(signals, pd.Series):
            raise TypeError("generate_signals must return a pandas Series")
        if not signals.index.equals(bars.index):
            raise ValueError("returned Series must use the same index as bars")
        out[key] = [None if pd.isna(v) else float(v) for v in signals.to_numpy(dtype=float)]
    return json.dumps(out)
"""

LOOKAHEAD_CUTS = (0.3, 0.5, 0.7, 0.9)
MARKET = "SPY"
RANK_WINDOWS = (21, 63, 126)


def add_context(
    bars: dict[str, pd.DataFrame], signals: pd.DataFrame | None = None
) -> dict[str, pd.DataFrame]:
    """Give every symbol's bars the same market context columns, built here in trusted code:

    - mkt_close: SPY's close (the market), for relative strength and market regime ideas
    - xs_rank_21, xs_rank_63, xs_rank_126: this stock's past return over that many days,
      ranked against the other stocks on the same day (0 = worst, 1 = best), for momentum
      across stocks. SPY itself gets 0.5.

    - sig_<source>_<field>: data from approved signal sources (see trading/sources), the
      newest value published on or before day t. `signals` defaults to the saved files of the
      sources approved in sources.toml.

    Every value on day t uses data up to day t only.
    """
    from trading.sources import base as sources

    if signals is None:
        signals = sources.load(sources.approved())
    stocks = [s for s in bars if s != MARKET] or list(bars)
    closes = pd.DataFrame({s: bars[s]["close"] for s in stocks})
    market = bars[MARKET]["close"] if MARKET in bars else closes.mean(axis=1)
    ranks = {w: closes.pct_change(w).rank(axis=1, pct=True) for w in RANK_WINDOWS}
    out = {}
    for sym, df in bars.items():
        d = df.copy()
        d["mkt_close"] = market.reindex(d.index)
        for w in RANK_WINDOWS:
            d[f"xs_rank_{w}"] = ranks[w][sym].reindex(d.index) if sym in stocks else 0.5
        if len(signals):
            d = d.join(sources.columns_for(sym, signals, d.index))
        out[sym] = d
    return out


@dataclass
class EvalResult:
    ok: bool
    stage: str  # "passed", "static", "sandbox", "contract" or "lookahead"
    error: str = ""
    violations: list[str] = field(default_factory=list)
    positions: dict[str, pd.Series] = field(default_factory=dict)


def _change_future(bars: pd.DataFrame, cut: int, mode: str, seed: int = 0) -> pd.DataFrame:
    """Same bars up to `cut`, different bars after it.

    "mirror" flips every later daily move (up becomes down), so a strategy that peeks at
    tomorrow's direction always changes its signal. "noise" replaces the future with a random
    walk, which catches peeks at levels or volume.
    """
    out = bars.copy()
    tail = len(out) - cut - 1
    if tail <= 0:
        return out
    prices = ["open", "high", "low", "close"]
    anchor = out["close"].iloc[cut]
    ranks = [c for c in out.columns if c.startswith("xs_rank_")]
    signal_cols = [c for c in out.columns if c.startswith("sig_")]
    rng = np.random.default_rng(seed)
    for col in signal_cols:
        # mirror: reflect later values around today's, so a rise becomes a fall;
        # noise: replace them with random values on the same scale.
        values = pd.to_numeric(out[col], errors="coerce").astype(float)
        out[col] = values
        c = out.columns.get_loc(col)
        future = values.iloc[cut + 1 :].to_numpy(dtype=float)
        past = values.iloc[: cut + 1].dropna()
        if mode == "mirror" and len(past):
            out.iloc[cut + 1 :, c] = 2 * past.iloc[-1] - future
        else:
            spread = float(values.std()) if values.notna().sum() > 1 else 1.0
            centre = float(values.mean()) if values.notna().any() else 0.0
            out.iloc[cut + 1 :, c] = rng.normal(centre, spread or 1.0, len(future))
    if mode == "mirror":
        future = out[prices].iloc[cut + 1 :]
        mirrored = anchor * anchor / future
        mirrored["high"], mirrored["low"] = mirrored["low"].copy(), mirrored["high"].copy()
        out.iloc[cut + 1 :, [out.columns.get_loc(c) for c in prices]] = mirrored[prices].to_numpy()
        if "mkt_close" in out:
            m = out.columns.get_loc("mkt_close")
            m_anchor = out.iloc[cut, m]
            out.iloc[cut + 1 :, m] = m_anchor * m_anchor / out.iloc[cut + 1 :, m]
        for col in ranks:
            c = out.columns.get_loc(col)
            out.iloc[cut + 1 :, c] = 1.0 - out.iloc[cut + 1 :, c]
    else:
        factor = np.exp(np.cumsum(rng.normal(0, 0.03, tail)))
        for col in prices:
            out.iloc[cut + 1 :, out.columns.get_loc(col)] = anchor * factor
        out.iloc[cut + 1 :, out.columns.get_loc("volume")] = rng.integers(1, 10**7, tail)
        if "mkt_close" in out:
            m = out.columns.get_loc("mkt_close")
            m_factor = np.exp(np.cumsum(rng.normal(0, 0.02, tail)))
            out.iloc[cut + 1 :, m] = out.iloc[cut, m] * m_factor
        for col in ranks:
            out.iloc[cut + 1 :, out.columns.get_loc(col)] = rng.uniform(0, 1, tail)
    return out


BACKFILL_METHODS = {"bfill", "backfill"}


def lookahead_patterns(source: str) -> list[str]:
    """Plain-code scan for ways a strategy reads future rows. These were rules in the
    reviewer's prompt; as code they're checked every time, for free, before any agent call."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []  # the sandbox reports syntax errors itself
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        name, line = node.func.attr, node.lineno
        if name == "shift":
            args = list(node.args) + [k.value for k in node.keywords if k.arg == "periods"]
            if args and _is_negative(args[0]):
                found.append(f"line {line}: shift with a negative step reads future rows")
        elif name == "rolling" and any(
            k.arg == "center" and isinstance(k.value, ast.Constant) and k.value.value is True
            for k in node.keywords
        ):
            found.append(f"line {line}: a centered rolling window reads future rows")
        elif name in BACKFILL_METHODS:
            found.append(f"line {line}: {name}() fills gaps with later values")
        elif name == "fillna" and any(
            k.arg == "method"
            and isinstance(k.value, ast.Constant)
            and k.value.value in BACKFILL_METHODS
            for k in node.keywords
        ):
            found.append(f"line {line}: fillna with a back-fill method uses later values")
    return sorted(found, key=lambda f: int(f.split()[1].rstrip(":")))


def _is_negative(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return isinstance(node.operand, ast.Constant) and isinstance(
            node.operand.value, int | float
        )
    return isinstance(node, ast.Constant) and isinstance(node.value, int | float) and node.value < 0


def evaluate_candidate(
    source: str,
    bars: dict[str, pd.DataFrame],
    *,
    timeout_s: float = 300,
    signals: pd.DataFrame | None = None,
) -> EvalResult:
    peeks = lookahead_patterns(source)
    if peeks:
        return EvalResult(False, "lookahead", "reads future data", peeks)
    plain = bars
    bars = add_context(bars, signals)
    payload = {sym: df.to_csv() for sym, df in bars.items()}
    probe = sorted(bars)[0]
    n = len(bars[probe])
    cuts = [int(n * c) for c in LOOKAHEAD_CUTS]
    variants = [(cut, mode) for cut in cuts for mode in ("mirror", "noise")]
    for i, (cut, mode) in enumerate(variants):
        payload[f"lookahead|{cut}|{mode}"] = _change_future(bars[probe], cut, mode, i).to_csv()

    result = run_untrusted(
        source, DRIVER, json.dumps(payload), allowed_imports=ALLOWED_IMPORTS, timeout_s=timeout_s
    )
    if result.violations:
        return EvalResult(False, "static", "failed the static check", result.violations)
    if not result.ok:
        return EvalResult(False, "sandbox", result.error or "sandbox run failed")

    raw = json.loads(result.output)
    positions = {}
    try:
        for sym, df in plain.items():
            series = pd.Series(raw[sym], index=df.index, dtype=float)
            positions[sym] = validate_positions(series, df)
    except ContractError as exc:
        return EvalResult(False, "contract", str(exc))

    base = np.asarray(raw[probe], dtype=float)
    for cut, mode in variants:
        scrambled = np.asarray(raw[f"lookahead|{cut}|{mode}"], dtype=float)
        if not np.allclose(base[: cut + 1], scrambled[: cut + 1], equal_nan=True):
            first = int(np.argmax(~np.isclose(base[: cut + 1], scrambled[: cut + 1])))
            return EvalResult(
                False,
                "lookahead",
                f"signal on day {first} changed when only bars after day {cut} changed",
            )
    return EvalResult(True, "passed", positions=positions)
