from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from trading.broker.planner import plan_orders
from trading.broker.risk import RiskLimits
from trading.broker.wash import guard, wash_sale_report
from trading.engine.wash_rule import apply_wash_rule

DAYS = pd.date_range("2025-01-01", periods=80, freq="D")


def _series(values):
    return pd.Series(values, index=DAYS[: len(values)], dtype=float)


# The backtest rule


def test_no_rebuy_within_30_days_after_a_loss_sale():
    close = _series([100, 90] + [90] * 20)
    wanted = _series([1, 0, 1] + [1] * 19)
    held = apply_wash_rule(wanted, close)
    assert held.iloc[1] == 0 and held.iloc[2:].max() == 0


def test_rebuy_allowed_after_31_days():
    close = _series([100, 90] + [90] * 40)
    wanted = _series([1, 0] + [1] * 40)
    held = apply_wash_rule(wanted, close)
    assert held.iloc[31] == 0  # 30 days after the sale: still blocked
    assert held.iloc[32] == 1  # 31 days after: allowed


def test_a_gain_sale_blocks_nothing():
    close = _series([100, 110, 110])
    held = apply_wash_rule(_series([1, 0, 1]), close)
    assert list(held) == [1, 0, 1]


def test_partial_amounts_count_by_lot():
    # Buy 0.5 at 100, add 0.5 at 120 later than 30 days, then trim 0.5 at 110:
    # first in, first out sells the 100 lot at a gain, so nothing is blocked.
    close = _series([100] + [100] * 34 + [120, 110, 110])
    wanted = _series([0.5] * 35 + [1.0, 0.5, 1.0])
    held = apply_wash_rule(wanted, close)
    assert held.iloc[-2] == pytest.approx(0.5) and held.iloc[-1] == pytest.approx(1.0)


def test_loss_sale_with_recent_buys_sells_everything():
    # Hold 0.5 bought at 100, add 0.5 at 100 five days ago, sell 0.5 at 90: a loss while
    # recently bought shares are held, so the whole position goes.
    close = _series([100, 100, 100, 100, 100, 100, 90])
    wanted = _series([0.5, 0.5, 1, 1, 1, 1, 0.5])
    held = apply_wash_rule(wanted, close)
    assert held.iloc[-1] == 0


# The account report and guard

NOW = datetime(2025, 3, 1, tzinfo=UTC)


def _order(side, days_ago, loss=False, qty=10, closed=False):
    return {
        "ts": (NOW - timedelta(days=days_ago)).isoformat(),
        "symbol": "NVDA",
        "side": side,
        "qty": qty,
        "ok": True,
        "loss": loss,
        "price": 90.0,
        "avg_cost": 100.0,
        "closed_position": closed,
    }


def test_report_flags_a_rebuy_within_30_days():
    report = wash_sale_report([_order("sell", 20, loss=True), _order("buy", 5)])
    assert report["wash_sales"] == 1 and report["blocked_loss_usd"] == 100.0


def test_report_ignores_a_rebuy_after_31_days():
    report = wash_sale_report([_order("sell", 40, loss=True), _order("buy", 5)])
    assert report["wash_sales"] == 0


def test_report_ignores_gain_sales():
    assert wash_sale_report([_order("sell", 5), _order("buy", 2)])["wash_sales"] == 0


def test_report_flags_a_buy_before_a_partial_loss_sale():
    report = wash_sale_report([_order("buy", 10), _order("sell", 5, loss=True)])
    assert report["wash_sales"] == 1


def test_report_allows_a_buy_before_a_full_close():
    report = wash_sale_report([_order("buy", 10), _order("sell", 5, loss=True, closed=True)])
    assert report["wash_sales"] == 0


def test_guard_blocks_buys_after_a_loss_sale():
    blocked, recent = guard([_order("sell", 10, loss=True), _order("buy", 40)], NOW)
    assert blocked == {"NVDA": "2025-03-21"} and recent == set()


# The planner


def test_planner_skips_blocked_buys_and_sells_all_on_a_loss_with_recent_buys(tmp_path):
    limits = RiskLimits(kill_switch_file="KILL", max_position_pct=1.0)
    plan = plan_orders(
        equity=100_000,
        last_equity=100_000,
        positions={"AAA": 100},
        prices={"AAA": 90.0, "BBB": 50.0},
        weights={"AAA": 0.05, "BBB": 0.1},
        limits=limits,
        root=tmp_path,
        avg_cost={"AAA": 100.0},
        wash_blocked={"BBB": "2025-03-21"},
        recent_buys={"AAA"},
    )
    assert [(o.symbol, o.side, o.qty, o.loss, o.closed_position) for o in plan.orders] == [
        ("AAA", "sell", 100, True, True)
    ]
    assert any("BBB: no buy until 2025-03-21" in n for n in plan.notes)
