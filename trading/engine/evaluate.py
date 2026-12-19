"""Run a candidate strategy safely and check it obeys the contract and can't see the future."""

from __future__ import annotations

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
    if mode == "mirror":
        future = out[prices].iloc[cut + 1 :]
        mirrored = anchor * anchor / future
        mirrored["high"], mirrored["low"] = mirrored["low"].copy(), mirrored["high"].copy()
        out.iloc[cut + 1 :, [out.columns.get_loc(c) for c in prices]] = mirrored[prices].to_numpy()
    else:
        rng = np.random.default_rng(seed)
        factor = np.exp(np.cumsum(rng.normal(0, 0.03, tail)))
        for col in prices:
            out.iloc[cut + 1 :, out.columns.get_loc(col)] = anchor * factor
        out.iloc[cut + 1 :, out.columns.get_loc("volume")] = rng.integers(1, 10**7, tail)
    return out


def evaluate_candidate(
    source: str, bars: dict[str, pd.DataFrame], *, timeout_s: float = 60
) -> EvalResult:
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
        for sym, df in bars.items():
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
