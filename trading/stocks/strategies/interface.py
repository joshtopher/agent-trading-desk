"""The contract every strategy fills.

A strategy is one Python file that defines:

    def generate_signals(bars: pandas.DataFrame) -> pandas.Series

`bars` holds daily bars for ONE symbol, indexed by date (oldest first), with columns open,
high, low, close, volume, plus market context that uses no future data: mkt_close (SPY's
close, the market) and xs_rank_21, xs_rank_63, xs_rank_126 (this stock's past return over
that many days ranked against the other stocks that day, 0 = worst, 1 = best; NaN early on,
0.5 for SPY itself). When signal sources are approved, bars also have sig_<source>_<field>
columns: the newest value published on or before that day, NaN before the first. Return a
Series on the same index with the target position for the NEXT day, between 0.0 (flat) and
1.0 (fully long). The backtester applies the signal from day t to the return from t to t+1,
so a signal may use bars up to and including day t, never later ones. No shorting in version
1.

Allowed imports: numpy, pandas, math. No file, network or process access.
"""

from __future__ import annotations

import pandas as pd

ALLOWED_IMPORTS = frozenset({"numpy", "pandas", "math"})
BAR_COLUMNS = ("open", "high", "low", "close", "volume")


class ContractError(ValueError):
    pass


def validate_positions(positions: pd.Series, bars: pd.DataFrame) -> pd.Series:
    """Check a strategy's output and return it as clean floats."""
    if not isinstance(positions, pd.Series):
        raise ContractError(f"expected a pandas Series, got {type(positions).__name__}")
    if len(positions) != len(bars) or not positions.index.equals(bars.index):
        raise ContractError("positions must have the same index as bars")
    values = pd.to_numeric(positions, errors="coerce").astype(float)
    if values.isna().any():
        raise ContractError("positions contain NaN or non-numbers")
    if (values < 0).any() or (values > 1).any():
        raise ContractError("positions must be between 0.0 and 1.0")
    return values
