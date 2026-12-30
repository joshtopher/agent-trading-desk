"""The stock desk, as the shared code sees it. `data` is {symbol: daily bars}."""

from __future__ import annotations

import pandas as pd

from trading.core import sources
from trading.core.checks import EvalResult
from trading.core.desk import Desk
from trading.core.history import _round
from trading.core.metrics import BacktestResult
from trading.stocks.engine import backtest, evaluate
from trading.stocks.engine.data import stopped
from trading.stocks.strategies.baselines import buy_and_hold


def holdings(positions: dict[str, pd.Series], bars: dict[str, pd.DataFrame], dollars: float):
    """The stocks a strategy wants today with its own money: each stock its latest signal is in.

    Money splits like the order planner (planner.strategy_targets): an equal slice per stock it
    wants today, times its signal (0 to 1). The dashboard uses these slices to split the paper
    account's real positions between strategies. "since" is the first day of its current run
    in the stock, and "entry_price" that day's close.
    """
    symbols = sorted(set(positions) - set(stopped(bars)))
    latest = {
        s: float(positions[s].reindex(bars[s]["close"].index).fillna(0.0).iloc[-1]) for s in symbols
    }
    wanted = [s for s in symbols if latest[s] > 0]
    out = []
    for sym in symbols:
        closes = bars[sym]["close"]
        pos = positions[sym].reindex(closes.index).fillna(0.0)
        size = float(min(1.0, pos.iloc[-1]))
        if size <= 0:
            continue
        held = (pos > 0).to_numpy()[::-1]
        run = len(held) if held.all() else int(held.argmin())
        since = pos.index[-run]
        entry, price = float(closes.loc[since]), float(closes.iloc[-1])
        value = dollars * size / len(wanted)
        out.append(
            {
                "symbol": sym,
                "size": _round(size, 3),
                "value_usd": _round(value, 2),
                "shares": _round(value / price, 2) if price else None,
                "price": _round(price, 2),
                "since": since.strftime("%Y-%m-%d"),
                "entry_price": _round(entry, 2),
                "gain_pct": _round(price / entry - 1) if entry else None,
            }
        )
    return out


class StockDesk(Desk):
    name = "stocks"
    extra_days = 252  # one year of trading days

    def symbols(self, data):
        return sorted(data)

    def days(self, data):
        return next(iter(data.values())).index

    def evaluate(self, source, data) -> EvalResult:
        return evaluate.evaluate_candidate(source, data)

    def daily_returns(self, positions, data) -> pd.Series:
        return backtest.daily_returns(positions, data)[0]

    def backtest(self, positions, data, *, period=None) -> BacktestResult:
        return backtest.run_backtest(positions, data, period=period)

    def benchmark(self, data, period) -> BacktestResult:
        """Buy every stock once and keep it."""
        held = {s: buy_and_hold.generate_signals(df) for s, df in data.items()}
        return backtest.run_backtest(held, data, period=period)

    def daily_positions(self, positions, data):
        return positions

    def holdings(self, positions, data, dollars):
        return holdings(positions, data, dollars)

    def signal_columns(self, root):
        return sources.describe_approved(root)

    def extra_scores(self, positions, data, period):
        """The same backtest, ignoring the wash sale rule."""
        plain = backtest.run_backtest(positions, data, period=period, wash_rule=False)
        return {"holdout_no_wash": plain.as_dict()}


DESK = StockDesk()
