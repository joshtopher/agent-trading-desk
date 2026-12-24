import pandas as pd
import pytest

from trading.core import metrics
from trading.core.gate import check_bar
from trading.core.metrics import split_index
from trading.stocks.engine.backtest import run_backtest


def bars_from(closes):
    idx = pd.bdate_range("2024-01-01", periods=len(closes), name="date")
    c = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0})


def test_flat_position_earns_nothing():
    bars = {"X": bars_from([100, 110, 121])}
    res = run_backtest({"X": pd.Series(0.0, index=bars["X"].index)}, bars)
    assert res.total_return == 0 and res.trades == 0


def test_signal_applies_to_next_day_without_costs():
    bars = {"X": bars_from([100, 110, 121])}
    pos = pd.Series([1.0, 1.0, 1.0], index=bars["X"].index)
    res = run_backtest({"X": pos}, bars, fee_bps=0, slippage_bps=0)
    assert res.total_return == pytest.approx(0.21)


def test_costs_reduce_returns():
    bars = {"X": bars_from([100, 110, 121])}
    pos = pd.Series([1.0, 1.0, 1.0], index=bars["X"].index)
    with_cost = run_backtest({"X": pos}, bars, fee_bps=10, slippage_bps=10)
    assert with_cost.total_return < 0.21


def test_max_drawdown():
    assert metrics.max_drawdown(pd.Series([1.0, 1.2, 0.9, 1.3])) == pytest.approx(0.25)


def test_split_keeps_last_days_out():
    idx = pd.bdate_range("2024-01-01", periods=300)
    train, holdout = split_index(idx, 126)
    assert len(holdout) == 126 and train[-1] < holdout[0]


def test_gate():
    from trading.core.metrics import BacktestResult

    base = BacktestResult(0.1, 0.8, 0.1, 10, 126)
    good = BacktestResult(0.2, 1.2, 0.1, 40, 126)
    assert check_bar(good, base).passed
    weak = BacktestResult(0.0, 0.5, 0.3, 5, 126)
    reasons = " ".join(check_bar(weak, base).reasons)
    assert "no_edge" in reasons and "too_risky" in reasons and "too_few_trades" in reasons


def test_bars_reach_the_day_that_just_closed():
    from datetime import UTC, date, datetime

    import pandas as pd

    from trading.stocks.engine.data import _bars_end, drop_unfinished_day

    # 4:30 PM in New York, Monday Dec 21: Monday's bar must be included
    after_close = datetime(2026, 12, 21, 21, 30, tzinfo=UTC)
    assert _bars_end(None, after_close) > datetime(2026, 12, 21, 21, 0, tzinfo=UTC)
    assert _bars_end(date(2026, 12, 18)) == datetime(2026, 12, 19, tzinfo=UTC)

    idx = pd.to_datetime(["2026-12-18", "2026-12-21"])
    df = pd.DataFrame({"close": [1.0, 2.0]}, index=idx)
    assert len(drop_unfinished_day(df, after_close)) == 2
    midday = datetime(2026, 12, 21, 17, 0, tzinfo=UTC)  # noon in New York
    assert list(drop_unfinished_day(df, midday)["close"]) == [1.0]
