"""The options desk's daily loop, its trading program and its orders. Nothing is sent."""

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from trading.core.paths import Paths
from trading.options import daily_loop
from trading.options.engine.synthetic import SyntheticQuotes, synthetic_market
from trading.options.live.book import Book
from trading.options.live.broker import NotFilled, PaperBroker, PracticeBroker
from trading.options.live.fast_loop import Trader
from trading.options.strategist import BRIEF, FAMILIES
from trading.options.structures import STRUCTURES, Contract

NEW_YORK = ZoneInfo("America/New_York")
AFTER_TEN = (
    'STRUCTURE = "bull_call_spread"\nDAYS_TO_EXPIRY = 7\n\n\ndef generate_signals(bars):\n'
    "    at = bars.index.hour * 60 + bars.index.minute\n"
    "    on = (at >= 600) & (at < 660)\n"
    "    return bars['close'] * 0 + on.astype(float)\n"
)


def test_daily_loop_dry_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = Paths(tmp_path, desk="options")
    p.approved.mkdir(parents=True)
    source = Path(daily_loop.__file__).parent / "strategies/baselines/calm_condor.py"
    shutil.copy(source, p.approved / "calm_condor.py")
    args = ["--synthetic", "--dry-run", "--ai-rounds", "2", "--root", "."]
    assert daily_loop.main(args) == 0
    rounds = [json.loads(x) for x in p.rounds.read_text().splitlines()]
    assert rounds[1]["stage"] == "lookahead"
    site = json.loads((p.site / "strategies.json").read_text())
    condor = next(r for r in site["strategies"] if r["name"] == "calm_condor")
    assert condor["status"] == "live" and condor["sleeve_usd"] == pytest.approx(12_500)
    morning = next(r for r in site["strategies"] if r["name"] == "dry_morning")
    assert morning["structure"] == "long_call"
    page = (Path(daily_loop.__file__).parents[2] / "site/options.js").read_text(encoding="utf-8")
    assert set(re.findall(r"\b(?:row|r)\.([a-z_]+)", page)) <= set(condor) | set(morning)
    assert all(f"  {name}: [" in page for name in STRUCTURES)
    assert (p.runs / "iv.csv").exists()
    # The stock desk's files are untouched.
    assert not (tmp_path / "runs/stocks").exists()


def test_the_strategist_is_told_the_rules():
    assert "iron_condor" in BRIEF.contract and "20 trading days" in BRIEF.contract
    assert set(BRIEF.schema["properties"]["family"]["enum"]) == set(FAMILIES)


# The trading program


class FakeFeed:
    """Yesterday's kind of feed: replays the made-up market one minute at a time."""

    def __init__(self, days=25):
        self.market = synthetic_market(("SPY", "AAA"), n_days=days)
        self.iv = self.market.iv
        self.now = None
        self.prices = SyntheticQuotes(self.market.minutes)
        self.fresh = True

    def at(self, text) -> datetime:
        self.now = pd.Timestamp(text)
        return self.now.to_pydatetime().replace(tzinfo=NEW_YORK)

    def tables(self):
        return {
            s: self.market.bars_for(s)[lambda d: d.index < self.now] for s in self.market.minutes
        }

    def expiries(self, symbol):
        return self.market.expiries[symbol]

    def quotes(self, contracts, now):
        if not self.fresh:
            return {}
        asked = self.prices.fills([(c, self.now) for c in contracts])
        return {c: (low, high) for (c, _), (high, low, _) in asked.items()}


@pytest.fixture
def trader(tmp_path):
    feed = FakeFeed()
    book = Book.load(tmp_path / "book.json")
    return Trader(feed, PracticeBroker(), book, {"ten": AFTER_TEN}, {"ten": 12_500.0})


def test_it_opens_when_the_signal_turns_on_and_closes_when_it_turns_off(trader, tmp_path):
    feed = trader.feed
    day = "2024-03-05"
    assert trader.step(feed.at(f"{day} 10:00")) == []  # the 9:59 minute: off
    opened = trader.step(feed.at(f"{day} 10:01"))
    assert {(e["symbol"], e["what"]) for e in opened} == {("SPY", "opened"), ("AAA", "opened")}
    assert all(e["practice"] for e in opened)
    assert trader.step(feed.at(f"{day} 10:02")) == []  # already holding
    # A restart finds the same positions.
    again = Book.load(tmp_path / "book.json")
    assert len(again.positions) == 2 and again.positions[0].strategy == "ten"
    trader.update_values(feed.at(f"{day} 10:30"))
    status = trader.status(feed.at(f"{day} 10:30"), stopped=False)
    assert status["mode"] == "practice" and len(status["positions"]) == 2
    assert status["positions"][0]["days_left"] >= 7
    closed = trader.step(feed.at(f"{day} 11:01"))
    assert {e["what"] for e in closed} == {"closed"} and not trader.book.positions


def test_a_loss_blocks_the_stock(trader):
    feed = trader.feed
    trader.step(feed.at("2024-03-05 10:01"))
    losses = {e["symbol"] for e in trader.step(feed.at("2024-03-05 11:01")) if e["profit"] < 0}
    assert set(trader.book.blocked) == losses
    trader.step(feed.at("2024-03-06 10:00"))
    second = {e["symbol"]: e["what"] for e in trader.step(feed.at("2024-03-06 10:01"))}
    assert {s for s, what in second.items() if what == "skipped"} == losses


def test_it_does_not_trade_when_stopped_or_on_old_prices(trader):
    feed = trader.feed
    assert trader.step(feed.at("2024-03-05 10:01"), allowed=False) == []
    assert not trader.book.positions
    feed.fresh = False
    trader.last_minute = None
    skipped = trader.step(feed.at("2024-03-05 10:01"))
    assert {e["detail"] for e in skipped} == {"no fresh option price"}


def test_positions_of_a_strategy_that_left_are_closed(trader):
    feed = trader.feed
    trader.step(feed.at("2024-03-05 10:01"))
    trader.strategies = {}
    log = trader.step(feed.at("2024-03-05 10:05"))
    assert {e["detail"] for e in log} == {"left the roster"} and not trader.book.positions


# Orders


class FakeClient:
    def __init__(self, status="filled", filled_qty=None):
        self.sent, self.cancelled = [], []
        self._status, self._qty = status, filled_qty

    def _order(self, request):
        legs = [
            SimpleNamespace(symbol=leg.symbol, filled_avg_price="1.5") for leg in request.legs or []
        ]
        qty = request.qty if self._qty is None else self._qty
        return SimpleNamespace(
            id=1, status=self._status, filled_avg_price="1.5", filled_qty=qty, legs=legs
        )

    def submit_order(self, request):
        self.sent.append(request)
        return self._order(request)

    def get_order_by_id(self, _):
        return self._order(self.sent[-1])

    def cancel_order_by_id(self, order_id):
        self.cancelled.append(order_id)


LONG, SHORT = Contract("SPY", "2024-03-15", "C", 510), Contract("SPY", "2024-03-15", "C", 520)


def test_a_spread_goes_as_one_order_with_one_price():
    client = FakeClient()
    broker = PaperBroker(client, sleep=lambda s: None)
    done = broker.open("bull_call_spread", [LONG, SHORT], 3, [2.0, 0.5], 505.0)
    [order] = client.sent
    assert order.limit_price == 1.5 and order.qty == 3
    assert [leg.position_intent.value for leg in order.legs] == ["buy_to_open", "sell_to_open"]
    assert done.prices == [1.5, 1.5] and done.qty == 3
    broker.close("bull_call_spread", [LONG, SHORT], 3, [2.5, 0.5], 505.0)
    assert client.sent[-1].limit_price == -2.0  # negative: money comes in
    intents = [leg.position_intent.value for leg in client.sent[-1].legs]
    assert intents == ["sell_to_close", "buy_to_close"]


def test_an_order_that_does_not_fill_is_cancelled():
    client = FakeClient(status="new", filled_qty=0)
    with pytest.raises(NotFilled):
        PaperBroker(client, wait_s=2, sleep=lambda s: None).open(
            "long_call", [LONG], 1, [2.0], 505.0
        )
    assert client.cancelled == [1]


def test_a_partly_filled_order_keeps_what_filled():
    client = FakeClient(status="canceled", filled_qty=2)
    client.submit_order = lambda r: (
        client.sent.append(r),
        SimpleNamespace(id=1, status="partially_filled", filled_qty=2, legs=None),
    )[1]
    states = iter(["partially_filled", "canceled"])
    client.get_order_by_id = lambda _: SimpleNamespace(
        id=1, status=next(states, "canceled"), filled_qty=2, filled_avg_price="2.0", legs=None
    )
    done = PaperBroker(client, wait_s=1, sleep=lambda s: None).open(
        "long_call", [LONG], 5, [2.0], 505.0
    )
    assert done.qty == 2


def test_heartbeat_only_worries_while_the_market_is_open():
    from datetime import timedelta

    from trading.options.live.heartbeat import problem

    now = datetime(2026, 12, 28, 11, 0, tzinfo=NEW_YORK)
    opened = now.replace(hour=9, minute=30)
    fine = {"updated": (now - timedelta(minutes=6)).isoformat()}
    old = {"updated": (now - timedelta(minutes=45)).isoformat()}
    assert problem(fine, now, opened) == "" and problem(old, now, None) == ""
    assert "45 minutes" in problem(old, now, opened)
    assert "never" in problem(None, now, opened)
    assert problem(None, opened + timedelta(minutes=5), opened) == ""
