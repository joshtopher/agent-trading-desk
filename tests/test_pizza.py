import json
from datetime import UTC, datetime

import pandas as pd
import pytest

from trading.sources import base
from trading.sources.pizza import PizzaIndex, daily_rows, snapshot
from trading.sources.registry import describe_approved

PAYLOAD = {
    "defcon_level": 4,
    "data": [
        {
            "place_id": "a",
            "name": "Pizza A",
            "is_closed_now": False,
            "current_popularity": 60,
            "percentage_of_usual": 200,
            "is_spike": True,
            "recorded_at": "2026-12-20T23:50:00Z",
        },
        {
            "place_id": "b",
            "name": "Pizza B",
            "is_closed_now": True,
            "current_popularity": 0,
            "percentage_of_usual": None,
            "is_spike": False,
            "recorded_at": "2026-12-20T23:50:00Z",
        },
        {
            "place_id": "c",
            "name": "Pizza C",
            "is_closed_now": False,
            "current_popularity": 30,
            "percentage_of_usual": 100,
            "is_spike": False,
            "recorded_at": "2026-12-20T23:50:00Z",
        },
    ],
}


def test_snapshot_keeps_each_place_and_the_level():
    snap = snapshot(PAYLOAD, now=datetime(2026, 12, 21, 0, 7, tzinfo=UTC))
    assert snap["defcon_level"] == 4 and len(snap["venues"]) == 3
    assert snap["venues"][1]["open"] is False


def test_daily_rows_use_new_york_days_dated_a_day_later_and_skip_closed_and_stale():
    fresh = snapshot(PAYLOAD, now=datetime(2026, 12, 21, 0, 7, tzinfo=UTC))  # 7:07 PM Dec 20 NY
    stale = snapshot(PAYLOAD, now=datetime(2026, 12, 21, 5, 7, tzinfo=UTC))  # 5h-old readings
    rows = daily_rows([fresh, stale])
    values = dict(zip(rows["field"], rows["value"], strict=True))
    assert set(rows["date"]) == {pd.Timestamp("2026-12-21")}
    assert set(rows["symbol"]) == {"*"}
    assert values == {"busy_avg": 150.0, "busy_max": 150.0, "spike_hours": 1.0}


def test_no_snapshots_keeps_saved_data(tmp_path):
    with pytest.raises(RuntimeError):
        PizzaIndex(path=tmp_path / "none.jsonl").fetch(None, None, [])


def test_collector_reads_saved_snapshots(tmp_path):
    path = tmp_path / "s.jsonl"
    snap = snapshot(PAYLOAD, now=datetime(2026, 12, 21, 0, 7, tzinfo=UTC))
    path.write_text(json.dumps(snap) + "\nnot json\n", encoding="utf-8")
    assert len(PizzaIndex(path=path).fetch(None, None, [])) == 3


def test_strategist_is_not_told_about_pizza_until_it_has_history(tmp_path):
    (tmp_path / "sources.toml").write_text('enabled = ["pizza"]', encoding="utf-8")
    assert describe_approved(tmp_path) == []
    days = pd.date_range("2027-01-01", periods=200, freq="D")
    rows = pd.DataFrame({"date": days, "symbol": "*", "field": "busy_avg", "value": 100.0})
    base.save("pizza", rows, tmp_path)
    assert any(line.startswith("sig_pizza_busy_avg") for line in describe_approved(tmp_path))
