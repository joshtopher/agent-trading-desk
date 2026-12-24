"""The dashboard site (site/) reads site/data/strategies.json. Check that the live loop writes
every field the site uses, and that the site's files are in place."""

import json
import re
import shutil
from pathlib import Path

from trading.core.paths import Paths
from trading.stocks import live_loop

ROOT = Path(__file__).resolve().parent.parent
BASELINES = ROOT / "trading/stocks/strategies/baselines"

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
TOP_FIELDS = {"updated", "roster_cap", "reserve_usd", "account", "market", "strategies"}


def test_site_files_point_at_the_data():
    html = (ROOT / "site/index.html").read_text(encoding="utf-8")
    app = "".join(
        (ROOT / f"site/{f}.js").read_text(encoding="utf-8") for f in ("app", "overview", "shared")
    )
    # a ?v= on each file makes browsers fetch the new copy after a change
    assert 'src="app.js' in html and 'href="styles.css' in html
    assert "No real money" in html
    # Every script is asked for with the same version, so a browser never mixes old and new.
    scripts = [html] + [f.read_text(encoding="utf-8") for f in (ROOT / "site").glob("*.js")]
    assert len(set(re.findall(r"\?v=(\w+)", "".join(scripts)))) == 1
    assert "site/data/stocks/" in app and "strategies.json" in app and "curves/" in app
    # Every field the site reads from a row must be one the live loop writes.
    used = set(re.findall(r"\b(?:row|r)\.([a-z_]+)", app))
    known = (
        ROW_FIELDS
        | LIVE_FIELDS
        | {"stage", "reason", "notes", "probation_until", "positions", "sold_profit_usd"}
    )
    assert used <= known | {"length"}, used - known


def test_live_loop_writes_what_the_site_reads(tmp_path, monkeypatch):
    p = Paths(tmp_path)
    p.approved.mkdir(parents=True)
    shutil.copy(BASELINES / "ma_cross.py", p.approved / "ma_cross.py")
    monkeypatch.chdir(tmp_path)
    assert live_loop.main(["--synthetic", "--dry-run", "--ai-rounds", "2", "--root", "."]) == 0

    data = json.loads((tmp_path / "site/data/stocks/strategies.json").read_text(encoding="utf-8"))
    assert TOP_FIELDS <= set(data)
    assert data["strategies"]
    for row in data["strategies"]:
        assert ROW_FIELDS <= set(row), ROW_FIELDS - set(row)
        assert row["status"] in {"live", "probation", "bench", "retired", "rejected"}
        assert row["status_history"][-1]["status"] == row["status"]
        for kind in row["curves"]:
            curve = json.loads(
                (tmp_path / f"site/data/stocks/curves/{row['name']}.{kind}.json").read_text()
            )
            assert len(curve["dates"]) == len(curve["equity"])
    live = next(r for r in data["strategies"] if r["name"] == "ma_cross")
    assert LIVE_FIELDS <= set(live)

    # A second run keeps the history and adds nothing when the status hasn't changed.
    assert live_loop.main(["--synthetic", "--dry-run", "--ai-rounds", "0", "--root", "."]) == 0
    again = json.loads((tmp_path / "site/data/stocks/strategies.json").read_text(encoding="utf-8"))
    row = next(r for r in again["strategies"] if r["name"] == "ma_cross")
    assert row["status_history"] == live["status_history"]


def test_status_history_records_each_change():
    from datetime import UTC, datetime

    from trading.core.history import _note_status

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

    from trading.stocks.desk import holdings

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


def test_real_results_split_by_who_bought_and_make_a_curve():
    from trading.core.history import real_curves, real_results

    account = {
        "positions": [
            {"symbol": "HLT", "cost_basis": 300, "market_value": 330, "unrealized_pl": 30},
            {"symbol": "CMG", "cost_basis": 100, "market_value": 90, "unrealized_pl": -10},
        ]
    }
    owners = {"HLT": {"a": 0.02, "b": 0.01}}  # HLT was bought for a and b
    wants = {"a": {"CMG": 100.0}, "b": {}, "c": {"HLT": 500.0}}  # c wants HLT now: not its stock
    r = real_results(account, owners, wants)
    assert round(r["a"]["profit"], 6) == 20 - 10 and round(r["b"]["profit"], 6) == 10
    assert "c" not in r

    log = [
        {"date": "2026-12-21", "strategy": "a", "profit": 10.0},
        {"date": "2026-12-21", "strategy": "a", "profit": 25.0},  # the day's last record wins
    ]
    c = real_curves(log, {"a": 12_500}, {"a": "2026-12-19"})["a"]
    assert c["dates"] == ["2026-12-19", "2026-12-21"] and c["equity"] == [1.0, 1.002]


def test_the_market_is_compared_on_the_accounts_days(tmp_path):
    from datetime import UTC, datetime

    import pandas as pd

    from trading.core import market
    from trading.core.history import account_by_day
    from trading.core.paths import append_jsonl

    paths = Paths(tmp_path)
    for ts, equity in (
        ("2026-12-20T03:00:00+00:00", 100.0),  # Saturday night in New York
        ("2026-12-21T23:00:00+00:00", 101.0),
        ("2026-12-22T03:00:00+00:00", 102.0),  # still Monday evening in New York
    ):
        append_jsonl(paths.equity_log, {"ts": ts, "equity": equity})
    account = account_by_day(paths)
    assert account == [
        {"date": "2026-12-19", "equity": 100.0},
        {"date": "2026-12-21", "equity": 102.0},
    ]

    days = pd.to_datetime(["2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22"])
    closes = pd.Series([90.0, 100.0, 110.0, 120.0], index=days)
    # While the market is open on the 22nd, that day doesn't count yet.
    done = market.finished_days(closes, datetime(2026, 12, 22, 18, tzinfo=UTC))
    assert done.index[-1] == days[2]
    [line] = market.lines([a["date"] for a in account], {"SPY": done})
    assert line == {"fund": "SPY", "name": "S&P 500", "closes": [100.0, 110.0]}
    late = pd.Series([1.0], index=days[-1:])  # no price for the first day: leave it out
    assert market.lines([a["date"] for a in account], {"SPY": late}) == []


def test_a_sale_is_credited_to_the_strategies_that_let_go(tmp_path):
    from trading.core import realized
    from trading.core.history import real_curves, sold_profit
    from trading.core.paths import append_jsonl

    paths = Paths(tmp_path)
    plans = [
        ("p1", "2026-12-21T02:00:00+00:00", {"a": {"HLT": 0.02}, "b": {"HLT": 0.02}}),
        ("p2", "2026-12-22T02:00:00+00:00", {"a": {}, "b": {"HLT": 0.02}}),  # a lets go
        ("p3", "2026-12-23T02:00:00+00:00", {"a": {}, "b": {}}),  # then b does
    ]
    for plan, ts, targets in plans:
        append_jsonl(paths.sent_plans, {"plan": plan, "ts": ts})
        realized.save_targets({"created": plan, "strategy_targets": targets}, paths)
        realized.save_targets({"created": plan, "strategy_targets": targets}, paths)  # only once
    assert len(paths.plan_targets.read_text().splitlines()) == 3

    def trade(ts, side, qty, price):
        return {"ts": ts, "symbol": "HLT", "side": side, "qty": qty, "price": price}

    fills = [
        trade("2026-12-21T14:30:00Z", "buy", 5, 90),
        trade("2026-12-21T14:31:00Z", "buy", 5, 110),  # 100 on average
        trade("2026-12-22T14:30:00Z", "sell", 5, 104),
        trade("2026-12-23T14:30:00Z", "sell", 5, 98),
    ]
    sold = realized.by_strategy(fills, paths)
    assert [(x["strategy"], round(x["profit"], 6)) for x in sold] == [("a", 20), ("b", -10)]

    # It counts from the day a strategy joined, and stays in its curve after the stock is gone.
    assert sold_profit(sold, "a", {"a": "2026-12-23"}) == 0
    log = [{"date": d, "strategy": "a", "profit": 0.0} for d in ("2026-12-21", "2026-12-22")]
    assert real_curves(log, {"a": 1000}, {"a": "2026-12-21"}, sold)["a"]["equity"] == [1.0, 1.02]
