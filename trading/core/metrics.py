"""Scores a backtest gets, and the split into training and unseen days."""

from __future__ import annotations

from dataclasses import asdict, dataclass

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


HOLDOUT_DAYS = 126  # about 6 months of trading days


@dataclass
class BacktestResult:
    total_return: float
    sharpe: float
    max_drawdown: float
    trades: int
    days: int

    def as_dict(self) -> dict:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(self).items()}


def split_index(index: pd.DatetimeIndex, holdout_days: int = HOLDOUT_DAYS):
    """Return (train_index, holdout_index). The holdout is the last `holdout_days` days."""
    return index[:-holdout_days], index[-holdout_days:]


def curve(returns: pd.Series) -> dict:
    """The value of $1 over time, for the dashboard."""
    equity = (1 + returns.fillna(0.0)).cumprod()
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in equity.index],
        "equity": [round(float(v), 5) for v in equity],
    }
