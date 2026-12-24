"""Big bets: honest tests on past prices, and a program that can't send a bet twice."""

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from trading.core.paths import read_jsonl
from trading.options.bigbets import engine, lab, live
from trading.options.bigbets.days import evaluate
from trading.options.bigbets.engine import Bet
from trading.options.bigbets.strategies.interface import (
    DAY_COLUMNS,
    ContractError,
    Settings,
    read_settings,
)
from trading.options.bigbets.synthetic import SyntheticBetPrices
from trading.options.engine.synthetic import synthetic_market
from trading.options.live import free_run, orders
from trading.options.structures import Contract

IDEA = """
BET = "call"
DISTANCE = 1.0
DAYS_TO_EXPIRY = 3
SHARE = 0.25
SELL_AT = 10
HOLD_DAYS = None


def score(days):
    return days["price"] / days["prev_close"] - 1
"""


@pytest.fixture(scope="module")
def market():
    made_up = synthetic_market(n_days=180)
    return engine.BetMarket(made_up, SyntheticBetPrices(made_up.minutes))


# ---------- the contract ----------


def test_settings_are_read_without_running_the_code():
    assert read_settings(IDEA) == Settings("call", 1.0, 3, 0.25, 10, None)
    for bad in (
        IDEA.replace("SHARE = 0.25", "SHARE = 1.5"),
        IDEA.replace("SELL_AT = 10", "SELL_AT = None + 1"),
        IDEA.replace('BET = "call"', 'BET = "sell_calls"'),
        IDEA.replace("DISTANCE = 1.0\n", ""),
    ):
        with pytest.raises(ContractError):
            read_settings(bad)


def test_an_idea_that_peeks_is_caught(market):
    assert evaluate(IDEA, market.tables).ok
    peeks = IDEA.replace(
        'return days["price"] / days["prev_close"] - 1',
        'return days["price"].iloc[::-1].rolling(2, min_periods=1).max().iloc[::-1]',
    )
    assert evaluate(peeks, market.tables).stage == "lookahead"


def test_a_days_row_holds_only_what_was_known_at_ten(market):
    table = market.tables["AAA"]
    minutes = market.market.minutes["AAA"]
    day = table.index[50]
    morning = minutes[(minutes.index >= day) & (minutes.index < day + pd.Timedelta(hours=10))]
    assert table.at[day, "price"] == morning["close"].iloc[-1]
    assert table.at[day, "high"] == morning["high"].max()
    yesterday = minutes[minutes.index.normalize() == table.index[49]]
    assert table.at[day, "prev_close"] == yesterday["close"].iloc[-1]
    assert table.at[day, "iv"] == pytest.approx(market.market.iv["AAA"].iloc[49])


# ---------- replaying bets ----------


def bet(day, symbol, paid, back, days=1, most=10_000):
    opened = pd.Timestamp(day) + pd.Timedelta(hours=10)
    made = Bet(symbol, opened, [], opened + pd.Timedelta(days=days), [paid], [back], None, most)
    return {opened.normalize(): [made]}


ALL = Settings("call", 1.0, 3, 1.0, None, None)


def test_a_bet_can_lose_its_cost_and_no_more():
    days = pd.bdate_range("2026-01-05", periods=5)
    report, result = engine.report(bet(days[0], "AAA", 1.0, 0.0), ALL, days, 1000.0)
    [made] = result.bets
    assert made.profit == pytest.approx(-made.paid * made.qty)
    assert (
        report["end"] == pytest.approx(1000 - made.paid * made.qty, abs=0.01) and report["end"] >= 0
    )
    assert report["to_zero"] == 1 and report["won"] == 0


def test_one_lucky_win_is_shown_for_what_it_is():
    days = pd.bdate_range("2026-01-05", periods=20)
    bets = bet(days[0], "AAA", 1.0, 0.0) | bet(days[3], "BBB", 1.0, 50.0)
    bets |= bet(days[6], "CCC", 1.0, 0.0)
    half = Settings("call", 1.0, 3, 0.5, None, None)
    report, _ = engine.report(bets, half, days, 10_000.0)
    assert report["best"]["symbol"] == "BBB" and report["best"]["share_of_wins"] == 1.0
    assert report["end"] > 50_000 and report["end_without_best"] < 3_000
    assert report["bets"] == 3 and report["to_zero"] == 2


def test_a_losing_stock_is_left_alone_for_30_days():
    days = pd.bdate_range("2026-01-05", periods=40)
    bets = bet(days[0], "AAA", 1.0, 0.0) | bet(days[5], "AAA", 1.0, 5.0)
    bets |= bet(days[30], "AAA", 1.0, 5.0)
    small = Settings("call", 1.0, 3, 0.1, None, None)
    result = engine.replay(bets, small, days, 10_000.0)
    assert [b.opened.normalize() for b in result.bets] == [days[0], days[30]]
    assert result.skipped["wash sale rule"] == 1


def test_no_bet_is_bigger_than_what_the_market_traded():
    days = pd.bdate_range("2026-01-05", periods=3)
    result = engine.replay(bet(days[0], "AAA", 0.1, 0.0, most=7), ALL, days, 10_000.0)
    assert result.bets[0].qty == 7


def test_an_offer_to_sell_fills_only_when_the_price_gets_there():
    when = pd.date_range("2026-01-05 10:15", periods=3, freq="15min")
    path = pd.DataFrame(
        {"high": [1, 9.9, 30], "low": 1.0, "price": [1, 5, 20], "volume": 10.0}, index=when
    )
    made = Bet("AAA", when[0], [], when[-1], [1.0])
    engine._sell_early(made, [path], 10)
    assert made.reached and made.closed == when[2] and made.prices_out == [10.0]


def test_the_whole_test_runs_and_keeps_the_final_months_to_itself(market, tmp_path):
    seen = []

    def improve(name, thesis, code, notes):
        seen.append(notes)
        return code.replace("SHARE = 0.25", "SHARE = 0.1")

    record = lab.run_idea("idea", "a thesis", IDEA, market, improve=improve)
    assert record["stage"] == "tested" and record["drafts"] == 3
    assert record["unseen"]["start"] == engine.START_MONEY
    final = f"${record['unseen']['end']:,.0f}"
    assert seen and not any(final in notes for notes in seen)
    lab.save(record, lab.Paths(tmp_path, desk="bigbets"), tmp_path / "strategies")
    [line] = lab.history_lines(lab.Paths(tmp_path, desk="bigbets"))
    assert final not in line and "final test" in line


def test_the_rule_is_money_made_with_no_limit_on_the_fall():
    wild = {"start": 12_500, "end": 20_000, "bets": 12, "lowest": 100.0}
    assert engine.verdict(wild, 13_000)[0]
    assert not engine.verdict({**wild, "end": 12_900}, 13_000)[0]
    assert not engine.verdict({**wild, "bets": 3}, 13_000)[0]


# ---------- placing bets ----------


class FakeBroker:
    """The options paper account: refuses a second order with the same name, like Alpaca."""

    def __init__(self, fills=True):
        self.orders = []
        self.fills = fills
        self.not_exercised = []

    def submit_order(self, r):
        if any(o.client_order_id == r.client_order_id for o in self.orders):
            raise RuntimeError("client_order_id must be unique")
        side = str(getattr(r.side, "value", r.side))
        held = sum(
            (1 if o.side == "buy" else -1) * o.filled_qty
            for o in self.orders
            if o.symbol == r.symbol
        )
        if side == "sell":
            assert r.qty <= held, "sold more than it holds"
        filled = side == "buy" and self.fills
        self.orders.append(
            SimpleNamespace(
                id=str(len(self.orders)),
                client_order_id=r.client_order_id,
                symbol=r.symbol,
                side=side,
                qty=r.qty,
                filled_qty=r.qty if filled else 0,
                filled_avg_price=r.limit_price if filled else None,
                limit_price=r.limit_price,
                status="filled" if filled else "new",
                submitted_at=self.now,
            )
        )

    def cancel_order_by_id(self, order_id):
        self.orders[int(order_id)].status = "canceled"

    def get_orders(self, filter):
        return list(self.orders)

    def post(self, path):
        self.not_exercised.append(path)

    def fill(self, order):
        order.status, order.filled_qty, order.filled_avg_price = (
            "filled",
            order.qty,
            order.limit_price,
        )


class FakePrices:
    def __init__(self, today, bid=0.45, ask=0.5):
        self.bid, self.ask = bid, ask
        index = pd.bdate_range(end=today, periods=5, name="date")
        table = pd.DataFrame(1.0, index=index, columns=list(DAY_COLUMNS))
        self._tables = {
            s: table.assign(price=1 + i / 10) for i, s in enumerate(("SPY", "AAA", "BBB"))
        }

    def tables(self, now):
        return self._tables

    def stocks(self, now):
        return dict.fromkeys(self._tables, 100.0)

    def volatility(self, symbol):
        return 0.4

    def listed(self, symbol, first):
        strikes = [float(k) for k in range(80, 121)]
        return "2027-01-08", {"C": strikes, "P": strikes}

    def quotes(self, contracts, now):
        return dict.fromkeys(contracts, (self.bid, self.ask))


DAYS = [d for d in pd.bdate_range("2026-12-01", "2027-02-26") if d != pd.Timestamp("2026-12-25")]


def at(text):
    return pd.Timestamp(text).tz_localize("America/New_York").tz_convert("UTC").to_pydatetime()


def desk(account, moment, *, send=True, code=IDEA, prices=None):
    """A fresh run of the program, as after any restart: it remembers nothing."""
    account.now = at(moment)
    today = pd.Timestamp(moment).normalize()
    player = live.Player("idea", code, read_settings(code), 10_000.0, "2026-12-28", False)
    made = live.Desk(
        [player],
        prices or FakePrices(today),
        orders.Broker(account, send=send),
        lambda: orders.read_orders(account),
        today + pd.Timedelta(hours=9.5),
        today + pd.Timedelta(hours=16),
        DAYS,
    )
    return made


def look(account, moment, **more):
    made = desk(account, moment, **more)
    made.look(at(moment))
    return made


def buys(account):
    return [o for o in account.orders if o.side == "buy"]


def test_it_bets_on_the_best_stock_with_the_right_share_of_its_money():
    account = FakeBroker()
    look(account, "2026-12-28 10:05")
    [order] = buys(account)
    assert Contract.parse(order.symbol).stock == "BBB"
    assert order.client_order_id == "bigbet.idea.20261228.buyC1"
    assert order.qty == 49  # a quarter of $10,000 at $50.04 each
    assert order.qty * order.limit_price * 100 <= 2_500


def test_a_run_that_restarts_or_starts_late_never_bets_twice():
    account = FakeBroker()
    for moment in ("10:05", "10:06", "11:30", "13:59"):
        look(account, f"2026-12-28 {moment}")
    assert len(buys(account)) == 1
    look(account, "2026-12-29 10:05")  # the next day it may bet again, on another stock
    assert [Contract.parse(o.symbol).stock for o in buys(account)] == ["BBB", "AAA"]


def test_two_runs_at_the_same_moment_send_one_bet():
    account = FakeBroker()
    first, second = desk(account, "2026-12-28 10:05"), desk(account, "2026-12-28 10:05")
    nothing_yet = orders.read_orders(account)
    first.look(at("2026-12-28 10:05"))
    second.read = lambda: nothing_yet  # it looked before the first one's order arrived
    second.look(at("2026-12-28 10:05"))
    assert len(buys(account)) == 1


def test_a_crash_right_after_sending_is_safe():
    account = FakeBroker()
    broken = desk(account, "2026-12-28 10:05")
    broken._say = lambda text: (_ for _ in ()).throw(RuntimeError("the run died"))
    with pytest.raises(RuntimeError):
        broken.look(at("2026-12-28 10:05"))
    look(account, "2026-12-28 10:20")
    assert len(buys(account)) == 1


def test_an_order_nobody_fills_is_tried_three_times_at_most():
    account = FakeBroker(fills=False)
    for minute in range(5, 25):
        look(account, f"2026-12-28 10:{minute:02}")
    assert [o.status for o in buys(account)] == ["canceled"] * 3


@pytest.mark.parametrize("moment", ["09:45", "14:00", "15:30"])
def test_no_bets_outside_its_hours(moment):
    account = FakeBroker()
    look(account, f"2026-12-28 {moment}")
    assert not account.orders


def test_practice_sends_nothing():
    account = FakeBroker()
    made = look(account, "2026-12-28 10:05", send=False)
    assert not account.orders and "buying 49" in made.log[0]


def test_its_offer_to_sell_is_renewed_each_day_and_only_once():
    account = FakeBroker()
    look(account, "2026-12-28 10:05")
    look(account, "2026-12-28 10:06")
    look(account, "2026-12-28 10:07")
    [offer] = [o for o in account.orders if o.side == "sell"]
    assert offer.qty == 49 and offer.limit_price == pytest.approx(5.05)  # 10 times the cost
    offer.status = "expired"
    look(account, "2026-12-29 09:35")
    offers = [o for o in account.orders if o.side == "sell"]
    assert [o.client_order_id[-14:] for o in offers] == ["target20261228", "target20261229"]


def test_when_the_broker_refuses_a_far_offer_it_watches_the_price():
    account = FakeBroker()
    look(account, "2026-12-28 10:05")
    send = account.submit_order

    def refuse_far_offers(r):
        if ".target" in r.client_order_id:
            raise RuntimeError("limit price too far from the market")
        send(r)

    account.submit_order = refuse_far_offers
    look(account, "2026-12-28 10:06")
    assert len(account.orders) == 1
    look(account, "2026-12-28 10:07", prices=FakePrices("2026-12-28", bid=5.1, ask=5.3))
    assert account.orders[-1].side == "sell" and account.orders[-1].limit_price == 5.1


def test_it_sells_on_the_last_afternoon():
    account = FakeBroker()
    look(account, "2026-12-28 10:05")
    look(account, "2027-01-08 09:35")
    assert account.not_exercised  # so it can't turn into shares
    look(account, "2027-01-08 14:45")  # takes the waiting offer back first
    look(account, "2027-01-08 14:46")
    sale = account.orders[-1]
    assert sale.side == "sell" and sale.limit_price == 0.45
    account.fill(sale)
    look(account, "2027-01-08 14:47")
    assert account.orders[-1] is sale


def test_a_lost_bet_blocks_the_stock_for_30_days():
    account = FakeBroker()
    look(account, "2026-12-28 10:05")
    bets = live.rebuild_bets(orders.read_orders(account), pd.Timestamp("2027-01-11"))
    assert bets[0].left == 0 and bets[0].received == 0  # it expired worth nothing
    look(account, "2027-01-11 10:05")
    assert [Contract.parse(o.symbol).stock for o in buys(account)] == ["BBB", "AAA"]


def test_both_ways_buys_a_call_and_a_put():
    account = FakeBroker()
    look(account, "2026-12-28 10:05", code=IDEA.replace('"call"', '"both"'))
    assert [Contract.parse(o.symbol).kind for o in buys(account)] == ["C", "P"]
    cost = sum(o.qty * o.limit_price * 100 for o in buys(account))
    assert cost <= 2_500


def test_the_kill_switch_stops_it(monkeypatch, tmp_path):
    from trading.options.live.github import NoGitHub

    monkeypatch.chdir(tmp_path)
    assert not free_run.stopped(NoGitHub())
    monkeypatch.setenv("TRADING_KILL_SWITCH", "1")
    assert free_run.stopped(NoGitHub())
    monkeypatch.delenv("TRADING_KILL_SWITCH")

    class File:  # someone added runs/KILL_SWITCH after this run started
        def _call(self, method, path):
            assert path == "contents/runs/KILL_SWITCH"
            return {}

    assert free_run.stopped(File())

    class Down:
        def _call(self, method, path):
            raise OSError

    assert free_run.stopped(Down())  # can't tell, so it waits


def test_only_the_options_paper_account_is_used():
    text = Path(free_run.__file__).read_text("utf-8")
    assert text.count("paper_client(") == 1 and 'paper_client("options")' in text
    assert 'require_keys("options")' in text
    flow = Path(".github/workflows/options-paper.yml").read_text("utf-8")
    assert "ALPACA_OPTIONS_API_KEY" in flow and "ALPACA_API_KEY" not in flow


def test_prices_follow_the_exchanges_steps():
    assert orders.tick(0.501) == 0.51 and orders.tick(0.509, down=True) == 0.5
    assert orders.tick(4.01) == 4.05 and orders.tick(4.04, down=True) == 4.0
    assert np.isclose(orders.tick(0.001, down=True), 0.01)


def test_the_clock_is_new_yorks():
    assert at("2026-12-28 10:05") == datetime(2026, 12, 28, 15, 5, tzinfo=UTC)


def test_what_trades_is_the_code_that_was_tested():
    tested = {r["name"]: r for r in read_jsonl(Path("runs/bigbets/rounds.jsonl"))}
    players = live.load_roster(lab.Paths(desk="bigbets"))
    assert players
    for player in players:
        record = tested[player.name]
        assert player.settings == Settings(**record["settings"])
        assert player.passed == record["passed"]
        assert player.money == engine.START_MONEY
