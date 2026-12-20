from datetime import UTC, datetime, timedelta

import pytest

from send_orders import refusal
from trading.broker.planner import Order, OrderPlan

NOW = datetime(2026, 12, 21, 21, 45, tzinfo=UTC)


def _plan(**kw):
    base = dict(
        orders=[Order("JNJ", "buy", 3, 762.0, "up to 1%")],
        created=(NOW - timedelta(minutes=10)).isoformat(),
        account={"equity": 100_000, "positions": {"AAPL": 5}},
    )
    return OrderPlan(**(base | kw))


def _why(plan, positions=None, sent=(), root=None):
    return refusal(
        plan,
        {"AAPL": 5} if positions is None else positions,
        now=NOW,
        already_sent=set(sent),
        root=root,
    )


def test_fresh_matching_plan_can_go(tmp_path):
    assert _why(_plan(), root=tmp_path) == ""


@pytest.mark.parametrize(
    "plan, expected",
    [
        (_plan(created=(NOW - timedelta(hours=13)).isoformat()), "stale"),
        (_plan(synthetic=True), "made-up"),
        (_plan(blocked="kill switch is on"), "says no orders"),
        (_plan(orders=[]), "no orders"),
        (_plan(created=""), "no creation time"),
    ],
)
def test_refuses_bad_plans(tmp_path, plan, expected):
    assert expected in _why(plan, root=tmp_path)


def test_never_sends_the_same_plan_twice(tmp_path):
    plan = _plan()
    assert "already sent" in _why(plan, sent=[plan.created], root=tmp_path)


def test_refuses_when_positions_changed(tmp_path):
    assert "positions changed" in _why(_plan(), positions={"AAPL": 5, "JNJ": 3}, root=tmp_path)


def test_kill_switch_stops_sending(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADING_KILL_SWITCH", "1")
    assert "kill switch" in _why(_plan(), root=tmp_path)


def test_plan_round_trips():
    plan = _plan()
    assert OrderPlan.from_dict(plan.as_dict()) == plan
