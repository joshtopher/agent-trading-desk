from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sharpe(daily_returns: pd.Series) -> float:
    std = daily_returns.std()
    if not std or np.isnan(std):
        return 0.0
    return float(daily_returns.mean() / std * np.sqrt(TRADING_DAYS))


def max_drawdown(equity: pd.Series) -> float:
    """Largest fall from a peak, as a positive fraction (0.2 = 20%)."""
    peak = equity.cummax()
    return float((1 - equity / peak).max())


def total_return(equity: pd.Series) -> float:
    return float(equity.iloc[-1] / equity.iloc[0] - 1)


def count_trades(positions: pd.DataFrame) -> int:
    """Number of position changes across all symbols."""
    return int((positions.diff().abs() > 1e-9).sum().sum())
