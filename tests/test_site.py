"""The dashboard site (site/) reads site/data/strategies.json. Check that the live loop writes
every field the site uses, and that the site's files are in place."""

import json
import re
import shutil
from pathlib import Path

import live_loop
from trading.pipeline import Paths

ROOT = Path(__file__).resolve().parent.parent
BASELINES = ROOT / "trading/strategies/baselines"

ROW_FIELDS = {
    "name",
    "description",
    "family",
    "tested",
    "status",
    "start",
    "gain_pct",
    "gain_source",
    "weight",
    "backtest_gain_pct",
    "backtest_sharpe",
    "status_history",
    "curves",
}
LIVE_FIELDS = {"sleeve_usd", "sleeve_profit_usd", "sharpe_today", "end"}
TOP_FIELDS = {"updated", "roster_cap", "reserve_usd", "account", "strategies"}


def test_site_files_point_at_the_data():
    html = (ROOT / "site/index.html").read_text(encoding="utf-8")
    app = (ROOT / "site/app.js").read_text(encoding="utf-8")
    # a ?v= on each file makes browsers fetch the new copy after a change
    assert 'src="app.js' in html and 'href="styles.css' in html
    assert "No real money" in html
    assert "site/data/" in app and "strategies.json" in app and "curves/" in app
    # Every field the site reads from a row must be one the live loop writes.
    used = set(re.findall(r"\b(?:row|r)\.([a-z_]+)", app))
    known = ROW_FIELDS | LIVE_FIELDS | {"stage", "reason", "notes", "probation_until", "positions"}
    assert used <= known | {"length"}, used - known


def test_live_loop_writes_what_the_site_reads(tmp_path, monkeypatch):
    p = Paths(tmp_path)
    p.approved.mkdir(parents=True)
    shutil.copy(BASELINES / "ma_cross.py", p.approved / "ma_cross.py")
    monkeypatch.chdir(tmp_path)
    assert live_loop.main(["--synthetic", "--dry-run", "--ai-rounds", "2", "--root", "."]) == 0

    data = json.loads((tmp_path / "site/data/strategies.json").read_text(encoding="utf-8"))
    assert TOP_FIELDS <= set(data)
    assert data["strategies"]
    for row in data["strategies"]:
        assert ROW_FIELDS <= set(row), ROW_FIELDS - set(row)
        assert row["status"] in {"live", "probation", "bench", "retired", "rejected"}
        assert row["status_history"][-1]["status"] == row["status"]
        for kind in row["curves"]:
            curve = json.loads(
                (tmp_path / f"site/data/curves/{row['name']}.{kind}.json").read_text()
            )
            assert len(curve["dates"]) == len(curve["equity"])
    live = next(r for r in data["strategies"] if r["name"] == "ma_cross")
    assert LIVE_FIELDS <= set(live)

    # A second run keeps the history and adds nothing when the status hasn't changed.
    assert live_loop.main(["--synthetic", "--dry-run", "--ai-rounds", "0", "--root", "."]) == 0
    again = json.loads((tmp_path / "site/data/strategies.json").read_text(encoding="utf-8"))
    row = next(r for r in again["strategies"] if r["name"] == "ma_cross")
    assert row["status_history"] == live["status_history"]


def test_status_history_records_each_change():
    from datetime import UTC, datetime

    from trading.live.history import _note_status

    now = datetime(2026, 12, 21, tzinfo=UTC)
    row = {"status": "live", "start": "2026-12-19", "tested": "2026-12-18"}
    _note_status(row, now)
    _note_status(row, now)
    row |= {"status": "bench", "end": "2026-12-21"}
    _note_status(row, now)
    row |= {"status": "retired", "end": "2026-12-30"}
    _note_status(row, now)
    assert row["status_history"] == [
        {"date": "2026-12-19", "status": "live"},
        {"date": "2026-12-21", "status": "bench"},
        {"date": "2026-12-30", "status": "retired"},
    ]


def test_holdings_lists_what_a_strategy_holds_today():
    import pandas as pd

    from trading.live.history import holdings

    idx = pd.date_range("2026-12-01", periods=5, freq="B")
    bars = {
        "AAA": pd.DataFrame({"close": [10.0, 11, 12, 13, 15]}, index=idx),
        "BBB": pd.DataFrame({"close": [5.0, 5, 5, 5, 5]}, index=idx),
    }
    positions = {
        "AAA": pd.Series([1, 0, 1, 1, 1], index=idx, dtype=float),
        "BBB": pd.Series([1, 1, 1, 1, 0], index=idx, dtype=float),
    }
    [held] = holdings(positions, bars, 10_000)
    assert held["symbol"] == "AAA"
    assert held["since"] == idx[2].strftime("%Y-%m-%d")
    assert held["entry_price"] == 12 and held["price"] == 15
    assert held["gain_pct"] == 0.25
    # the whole sleeve goes to the one stock it wants today
    assert held["value_usd"] == 10_000 and held["shares"] == round(10_000 / 15, 2)
