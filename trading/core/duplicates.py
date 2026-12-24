"""Catch a new strategy that trades the same way as one already tried.

A fingerprint is a strategy's positions on the training period, for every symbol. Two
strategies are duplicates when those positions are almost identical: nearly the same on
average, or moving together almost perfectly. Only training-period dates are used, so the
check never looks at held-out data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MAX_MEAN_DIFF = 0.02  # average gap between the two position series, on a 0..1 scale
MIN_CORRELATION = 0.97
MIN_OVERLAP_DAYS = 100


@dataclass
class Fingerprint:
    dates: np.ndarray  # datetime64[D]
    symbols: list[str]
    positions: np.ndarray  # days x symbols, float16

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.positions.astype(float), index=pd.DatetimeIndex(self.dates), columns=self.symbols
        )


def fingerprint(positions: dict[str, pd.Series], period: pd.DatetimeIndex) -> Fingerprint:
    symbols = sorted(positions)
    table = pd.DataFrame({s: positions[s] for s in symbols}).reindex(period).fillna(0.0)
    return Fingerprint(
        dates=table.index.to_numpy().astype("datetime64[D]"),
        symbols=symbols,
        positions=table.to_numpy().astype(np.float16),
    )


def save(fp: Fingerprint, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.savez_compressed(f, dates=fp.dates, symbols=np.array(fp.symbols), positions=fp.positions)


def load(path: Path) -> Fingerprint | None:
    """None for a missing file or a placeholder saved for a strategy that never ran."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    with np.load(path) as data:
        return Fingerprint(data["dates"], [str(s) for s in data["symbols"]], data["positions"])


def compare(a: Fingerprint, b: Fingerprint) -> tuple[float, float] | None:
    """Return (mean absolute difference, correlation) on the dates and symbols both have,
    or None when they overlap too little to judge."""
    fa, fb = a.frame(), b.frame()
    symbols = sorted(set(fa.columns) & set(fb.columns))
    dates = fa.index.intersection(fb.index)
    if not symbols or len(dates) < MIN_OVERLAP_DAYS:
        return None
    x = fa.loc[dates, symbols].to_numpy().ravel()
    y = fb.loc[dates, symbols].to_numpy().ravel()
    diff = float(np.abs(x - y).mean())
    if x.std() < 1e-9 or y.std() < 1e-9:
        corr = 1.0 if diff <= MAX_MEAN_DIFF else 0.0
    else:
        corr = float(np.corrcoef(x, y)[0, 1])
    return diff, corr


def find_duplicate(new: Fingerprint, others: dict[str, Fingerprint]) -> tuple[str, str] | None:
    """Return (name, why) for the first existing strategy the new one duplicates."""
    for name in sorted(others):
        result = compare(new, others[name])
        if result is None:
            continue
        diff, corr = result
        if diff <= MAX_MEAN_DIFF or corr >= MIN_CORRELATION:
            return name, f"positions differ by {diff:.3f} on average, correlation {corr:.2f}"
    return None
