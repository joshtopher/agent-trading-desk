"""Equal-weight, long-only daily backtest with fees and slippage."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from trading.engine import metrics
from trading.engine.wash_rule import apply_wash_rule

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


def daily_returns(
    positions: dict[str, pd.Series],
    bars: dict[str, pd.DataFrame],
    *,
    fee_bps: float = 1.0,
    slippage_bps: float = 5.0,
    wash_rule: bool = True,
) -> tuple[pd.Series, pd.DataFrame]:
    """Return (daily strategy returns, positions table) over the whole history.

    Signal on day t earns the close-to-close return from t to t+1. Each symbol gets an equal
    share of capital; the cost of every change in position is (fee + slippage) basis points
    of the traded amount. Positions first go through the wash sale rule (wash_rule.py), so a
    strategy is scored as it would really trade.
    """
    symbols = sorted(positions)
    closes = pd.DataFrame({s: bars[s]["close"] for s in symbols})
    pos = pd.DataFrame({s: positions[s] for s in symbols}).reindex(closes.index).fillna(0.0)
    if wash_rule:
        pos = pd.DataFrame({s: apply_wash_rule(pos[s], closes[s]) for s in symbols})
    next_return = closes.pct_change().shift(-1).fillna(0.0)
    weight = 1.0 / len(symbols)
    cost = pos.diff().abs().fillna(pos.abs()) * (fee_bps + slippage_bps) / 10_000
    daily = ((pos * next_return) - cost).sum(axis=1) * weight
    return daily, pos


def run_backtest(
    positions: dict[str, pd.Series],
    bars: dict[str, pd.DataFrame],
    *,
    period: pd.DatetimeIndex | None = None,
    fee_bps: float = 1.0,
    slippage_bps: float = 5.0,
    wash_rule: bool = True,
) -> BacktestResult:
    """Backtest the positions, optionally over one period only. See daily_returns."""
    daily, pos = daily_returns(
        positions, bars, fee_bps=fee_bps, slippage_bps=slippage_bps, wash_rule=wash_rule
    )
    if period is not None:
        daily = daily.loc[period]
        pos = pos.loc[period]
    equity = (1 + daily).cumprod()
    equity = pd.concat([pd.Series([1.0]), equity.reset_index(drop=True)])
    return BacktestResult(
        total_return=metrics.total_return(equity),
        sharpe=metrics.sharpe(daily),
        max_drawdown=metrics.max_drawdown(equity),
        trades=metrics.count_trades(pos),
        days=len(daily),
    )
