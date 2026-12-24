"""Strategies on trial: opened and closed step by step, with the broker's orders as the memory."""

from types import SimpleNamespace

import pandas as pd
import pytest

from tests.test_big_bets import DAYS, FakeBroker, at
from trading.options.engine.market import add_context
from trading.options.live import free_run, orders, trial
from trading.options.live.github import NoGitHub
from trading.options.structures import Contract

PUT = """
STRUCTURE = "long_put"
DAYS_TO_EXPIRY = 7


def generate_signals(bars):
    return (bars["close"] < 95).astype(float)
"""
BUYWRITE = PUT.replace("long_put", "covered_call")


HALF_DAY = pd.Timestamp("2026-12-24")


class Account(FakeBroker):
    """Fills what the test says, like the paper account."""

    fill_calls = True

    def submit_order(self, r):
        if any(o.client_order_id == r.client_order_id for o in self.orders):
            raise RuntimeError("client_order_id must be unique")
        side = str(getattr(r.side, "value", r.side))
        price = getattr(r, "limit_price", None)
        held = self.held(r.symbol)
        opening = str(getattr(r, "position_intent", "")).endswith("OPEN")
        if side == "sell" and not (orders.is_option(r.symbol) and opening):
            assert r.qty <= held, "sold more than it holds"
        if side == "sell" and opening:  # a sold call must be covered by shares
            assert self.held(Contract.parse(r.symbol).stock) >= 100 * r.qty
        fills = self.fill_calls or not orders.is_option(r.symbol)
        self.orders.append(
            SimpleNamespace(
                id=str(len(self.orders)),
                client_order_id=r.client_order_id,
                symbol=r.symbol,
                side=side,
                qty=r.qty,
                filled_qty=r.qty if fills else 0,
                filled_avg_price=(price or 90.0) if fills else None,
                status="filled" if fills else "new",
                submitted_at=self.now,
            )
        )

    def held(self, symbol):
        return sum(
            o.filled_qty * (1 if o.side == "buy" else -1) for o in self.orders if o.symbol == symbol
        )

    def names(self):
        return [o.client_order_id for o in self.orders]


class FakeFeed:
    """Minutes for two stocks. BBB drops below 95 at `drop`, and is back above it at `back`."""

    iv = {}

    def __init__(self, moment, drop, back=None, bid=1.0, ask=1.1):
        self.bid, self.ask = bid, ask
        moment = pd.Timestamp(moment)
        days = [d for d in DAYS if moment - pd.Timedelta(days=9) <= d <= moment]
        index = pd.DatetimeIndex(
            [
                m
                for d in days
                for m in pd.date_range(d + pd.Timedelta(hours=9.5), periods=390, freq="min")
            ]
        )
        index = index[index < moment]
        close = pd.Series(100.0, index=index)
        fall = close.copy()
        fall[index >= pd.Timestamp(drop)] = 90.0
        if back:
            fall[index >= pd.Timestamp(back)] = 100.0
        self._tables = {s: self._table(c) for s, c in {"SPY": close, "BBB": fall}.items()}

    @staticmethod
    def _table(close):
        df = pd.DataFrame({c: close for c in ("open", "high", "low", "close")}).assign(volume=1.0)
        return add_context(df, close)

    def tables(self):
        return self._tables

    def expiries(self, symbol):
        strikes = [float(k) for k in range(60, 140)]
        return {"2027-01-08": strikes, "2027-01-15": strikes}

    def quotes(self, contracts, now):
        return dict.fromkeys(contracts, (self.bid, self.ask))


def look(account, moment, drop="2026-12-28 10:00", *, code=PUT, stop=0.5, shares=None, **feed):
    account.now = at(moment)
    structure = "long_put" if "long_put" in code else "covered_call"
    player = trial.Player("idea", code, structure, 7, 12_500.0, stop, "2026-12-28")
    desk = trial.TrialDesk(
        [player],
        FakeFeed(moment, drop, **feed),
        orders.Broker(account, send=True),
        lambda: orders.read_orders(account),
        lambda: shares or {},
        [d + pd.Timedelta(hours=13 if d == HALF_DAY else 16) for d in DAYS],
    )
    desk.look(at(moment))
    return desk


def test_a_put_is_bought_once_however_often_it_looks():
    account = Account()
    for minute in ("10:05", "10:06", "11:40"):
        look(account, f"2026-12-28 {minute}")
    assert account.names() == ["trial.idea.BBB-20261228.open1"]
    assert account.orders[0].qty == 5  # a twentieth of $12,500 at $1.10 a share


def test_an_old_signal_opens_nothing():
    account = Account()
    look(account, "2026-12-28 10:05", drop="2026-12-23 12:00")
    assert not account.orders
    look(account, "2026-12-28 09:40", drop="2026-12-24 12:30")  # in the last hour of a half day
    assert len(account.orders) == 1


def test_it_closes_when_the_signal_turns_off_and_stays_closed():
    account = Account()
    look(account, "2026-12-28 10:05")
    for minute in ("13:05", "13:06", "13:07"):
        look(account, f"2026-12-28 {minute}", back="2026-12-28 13:00", bid=3.0, ask=3.1)
    assert [n.split(".")[-1] for n in account.names()] == ["open1", "closeout1"]
    assert account.held(account.orders[0].symbol) == 0


def test_a_covered_call_buys_the_shares_first_and_sells_the_call_once():
    account = Account()
    for minute in ("10:05", "10:06", "10:07", "10:08"):
        look(account, f"2026-12-28 {minute}", code=BUYWRITE)
    assert [n.split(".")[-1] for n in account.names()] == ["shares1", "call1"]
    assert account.held("BBB") == 100 and account.orders[1].qty == 1
    for minute in ("13:05", "13:06", "13:07"):  # the call first, then the shares
        look(account, f"2026-12-28 {minute}", code=BUYWRITE, back="2026-12-28 13:00")
    assert [n.split(".")[-1] for n in account.names()][2:] == ["closeout1", "sharesoutout1"]
    assert account.held("BBB") == 0


def test_shares_are_sold_again_when_nobody_buys_the_call():
    account = Account()
    look(account, "2026-12-28 10:05", code=BUYWRITE)
    account.fill_calls = False
    for minute in range(6, 25):
        look(account, f"2026-12-28 10:{minute:02}", code=BUYWRITE)
    steps = [n.split(".")[-1] for n in account.names()]
    assert steps == ["shares1", *(f"call{i}" for i in range(1, 6)), "sharesoutout1"]
    assert account.held("BBB") == 0


def test_it_closes_on_the_last_day():
    account = Account()
    look(account, "2026-12-28 10:05")
    assert account.orders[0].symbol.startswith("BBB270108P")
    look(account, "2027-01-08 14:59", drop="2026-12-28 10:00")
    assert len(account.orders) == 1
    look(account, "2027-01-08 15:00", drop="2026-12-28 10:00")
    assert account.names()[-1].endswith("closeout1")


def test_the_stop_closes_everything_for_good():
    account = Account()
    account.now = at("2026-12-28 10:05")
    look(account, "2026-12-28 10:05", stop=0.02)
    look(account, "2026-12-28 10:06", stop=0.02, bid=0.2, ask=0.3)  # down more than 2% of $12,500
    assert account.names()[-1].endswith("closestopout1")
    look(account, "2027-02-15 10:05", drop="2027-02-15 10:00", stop=0.02)
    assert len(account.orders) == 2


def test_a_loss_keeps_every_group_out_of_that_stock_for_30_days():
    account = Account()
    look(account, "2026-12-28 10:05")
    look(account, "2026-12-28 13:05", back="2026-12-28 13:00", bid=0.5, ask=0.6)
    now = orders.read_orders(account)
    assert "BBB" in orders.busy_stocks(now, pd.Timestamp("2027-01-26"))
    assert "BBB" not in orders.busy_stocks(now, pd.Timestamp("2027-01-27"))


def test_shares_taken_at_the_strike_are_counted_as_sold():
    account = Account()
    for minute in ("10:05", "10:06"):
        look(account, f"2026-12-28 {minute}", code=BUYWRITE)
    strike = Contract.parse(account.orders[1].symbol).strike
    desk = look(
        account, "2027-01-11 09:40", code=BUYWRITE, drop="2026-12-28 10:00", shares={"SPY": 1}
    )
    [h] = desk.holdings(orders.read_orders(account), pd.Timestamp("2027-01-11"))
    assert h.assigned == 100 * strike and not desk.left(h, pd.Timestamp("2027-01-11"))


def test_the_status_says_it_is_a_trial():
    account = Account()
    look(account, "2026-12-28 10:05")
    desk = look(account, "2026-12-28 10:06", bid=2.0, ask=2.1)
    status = desk.status(at("2026-12-28 10:06"))
    [row], [position] = status["strategies"], status["positions"]
    assert row["trial"] and row["stop"] == 0.5 and row["open_profit"] > 0
    assert position["qty"] == 5 and position["profit"] == pytest.approx(
        row["open_profit"], abs=0.02
    )


# ---------- a whole run ----------


class Clock:
    """A pretend day: sleeping moves the time."""

    def __init__(self, monkeypatch, start):
        self.now = pd.Timestamp(at(start))
        clock = self

        class Now(free_run.datetime):
            @classmethod
            def now(cls, tz=None):
                return clock.now.to_pydatetime()

        monkeypatch.setattr(free_run, "datetime", Now)
        monkeypatch.setattr(
            free_run,
            "time",
            SimpleNamespace(sleep=self.sleep, time=lambda: clock.now.timestamp()),
        )

    def sleep(self, seconds):
        self.now += pd.Timedelta(seconds=seconds)


class FakeRun:
    send = True
    open_at = pd.Timestamp("2026-12-28 09:30")
    close_at = pd.Timestamp("2026-12-28 16:00")

    def __init__(self, problems=(), broken=False):
        self.desks, self.problems, self.broken = {"trials": 1}, list(problems), broken
        self.looks, self.taken_back = [], 0

    def set_up(self, *paths):
        if self.broken:
            raise RuntimeError("no prices")

    def look(self, now):
        self.looks.append(now)
        return self.problems

    def take_back(self):
        self.taken_back += 1

    def status(self, now, mode):
        return {"mode": mode}


class FakeGitHub(NoGitHub):
    def __init__(self):
        self.saved = []

    def save_status(self, status):
        self.saved.append(status["mode"])


@pytest.fixture
def output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))
    return tmp_path / "out"


def test_a_run_waits_for_the_open_works_45_minutes_and_hands_over(monkeypatch, output):
    Clock(monkeypatch, "2026-12-28 05:00")
    run, github = FakeRun(), FakeGitHub()
    assert free_run.shift(run, github, None, None) == 0
    assert pd.Timestamp(run.looks[0]).tz_convert("America/New_York").strftime("%H:%M") == "09:31"
    assert len(run.looks) == 45 and output.read_text() == "again=true\n"
    assert set(github.saved) == {"paper"}


def test_a_run_far_too_early_or_after_the_close_does_nothing(monkeypatch, output):
    for start in ("2026-12-28 03:00", "2026-12-28 16:30"):
        Clock(monkeypatch, start)
        run = FakeRun()
        assert free_run.shift(run, FakeGitHub(), None, None) == 0
        assert not run.looks and not output.exists()


def test_the_last_run_of_the_day_ends_at_the_close(monkeypatch, output):
    Clock(monkeypatch, "2026-12-28 15:40")
    run = FakeRun()
    assert free_run.shift(run, FakeGitHub(), None, None) == 0
    assert len(run.looks) == 20 and not output.exists()


def test_the_kill_switch_takes_waiting_orders_back(monkeypatch, output, tmp_path):
    Clock(monkeypatch, "2026-12-28 11:00")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs/KILL_SWITCH").touch()
    run, github = FakeRun(), FakeGitHub()
    free_run.shift(run, github, None, None)
    assert not run.looks and run.taken_back and set(github.saved) == {"stopped"}


def test_a_run_that_keeps_failing_says_so_and_lets_another_try(monkeypatch, output):
    Clock(monkeypatch, "2026-12-28 11:00")
    assert free_run.shift(FakeRun(["no prices"]), FakeGitHub(), None, None) == 1
    assert output.read_text() == "again=true\n"
    assert free_run.shift(FakeRun(broken=True), FakeGitHub(), None, None) == 1
