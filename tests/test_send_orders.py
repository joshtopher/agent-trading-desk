from datetime import UTC, datetime, timedelta

import pytest

from trading.stocks.planner import Order, OrderPlan
from trading.stocks.send_orders import refusal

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


def test_owners_come_from_the_last_sent_plan(tmp_path, monkeypatch):
    import json

    from trading.stocks import plan_orders, send_orders

    plan = tmp_path / "order_plan.json"
    plan.write_text(
        json.dumps(
            {
                "created": "2026-12-22T03:04:06+00:00",
                "strategy_targets": {"a": {"HLT": 0.02, "CMG": 0.01}, "b": {"HLT": 0.01}, "c": {}},
            }
        )
    )
    out = tmp_path / "owners.json"
    monkeypatch.setattr(send_orders, "sent_ids", lambda: set())
    assert not plan_orders.save_owners(plan, out)  # never sent: it didn't buy anything
    monkeypatch.setattr(send_orders, "sent_ids", lambda: {"2026-12-22T03:04:06+00:00"})
    assert plan_orders.save_owners(plan, out)
    owners = json.loads(out.read_text())["owners"]
    assert owners == {"CMG": {"a": 0.01}, "HLT": {"a": 0.02, "b": 0.01}}
