"""The options desk's prices, contracts, checks and backtest, on made-up data."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading.options.desk import DESK
from trading.options.engine import backtest, black_scholes, market
from trading.options.engine.alpaca_data import before_the_delay
from trading.options.engine.evaluate import evaluate_candidate
from trading.options.engine.quotes import Quotes
from trading.options.engine.synthetic import synthetic_market
from trading.options.strategies.interface import (
    STRUCTURE_NAMES,
    ContractError,
    Signals,
    read_settings,
)
from trading.options.structures import STRUCTURES, Contract, money_needed, pick_contracts

BASELINES = Path("trading/options/strategies/baselines")
HEAD = 'STRUCTURE = "long_call"\nDAYS_TO_EXPIRY = 7\n\n\ndef generate_signals(bars):\n'


@pytest.fixture(scope="module")
def fake():
    return synthetic_market(n_days=70)


# Contracts and structures


def test_contract_symbols_go_both_ways():
    c = Contract("SPY", "2024-03-15", "C", 510.0)
    assert c.symbol == "SPY240315C00510000" and Contract.parse(c.symbol) == c
    assert Contract.parse("F240621P00012500") == Contract("F", "2024-06-21", "P", 12.5)
    assert c.worth_at_expiry(515) == 5 and c.worth_at_expiry(500) == 0


def test_the_contract_lists_every_structure():
    assert set(STRUCTURE_NAMES) == set(STRUCTURES)


def test_every_sold_option_is_covered():
    for s in STRUCTURES.values():
        for leg in s.legs:
            if leg.side > 0 or s.shares or s.name == "cash_secured_put":
                continue
            further = [
                x for x in s.legs
                if x.kind == leg.kind and x.side > 0
            ]  # fmt: skip
            assert further, s.name


def both(strikes):
    return {"C": strikes, "P": strikes}


def test_strikes_follow_the_expected_move():
    strikes = [float(k) for k in range(50, 151)]
    # 30% a year over 30 days is about 8.6 on a $100 stock
    condor = pick_contracts(
        STRUCTURES["iron_condor"], "X", 100, 0.30, "2024-03-15", 30, both(strikes)
    )
    assert [c.strike for c in condor] == [85, 91, 109, 115]
    # strikes too far apart: two legs would land on the same one
    assert pick_contracts(
        STRUCTURES["iron_condor"], "X", 100, 0.05, "2024-03-15", 5, both([90.0, 100.0, 110.0])
    ) is None  # fmt: skip


def test_money_needed():
    def need(name, strikes, prices, stock=100.0):
        s = STRUCTURES[name]
        legs = zip(s.legs, strikes, strict=True)
        contracts = [Contract("X", "2024-03-15", leg.kind, k) for leg, k in legs]
        return money_needed(s, contracts, prices, stock)

    assert need("long_call", [100], [2.0]) == 200
    assert need("bull_call_spread", [100, 105], [2.0, 0.5]) == 150
    assert need("bull_put_spread", [95, 90], [1.0, 0.4]) == pytest.approx(500 - 60)
    assert need("covered_call", [105], [1.0]) == 10_000 - 100
    assert need("cash_secured_put", [95], [1.0]) == 9_500 - 100


def test_implied_volatility_undoes_the_price():
    p = black_scholes.price("C", 100, 105, 30, 0.42)
    assert black_scholes.implied_volatility("C", p, 100, 105, 30) == pytest.approx(0.42, abs=1e-3)
    assert black_scholes.implied_volatility("C", 0.0, 100, 105, 30) is None


# Price tables


def _bar(day, clock, price, volume=100):
    t = pd.Timestamp(f"{day} {clock}", tz="America/New_York").tz_convert("UTC")
    return {"t": t.isoformat(), "o": price, "h": price, "l": price, "c": price, "v": volume}


def test_minutes_with_no_trade_keep_the_price_and_half_days_are_short():
    rows = [
        _bar("2024-07-02", "09:00", 1.0),  # before the open: left out
        _bar("2024-07-02", "09:30", 10.0),
        _bar("2024-07-02", "15:59", 12.0),
        _bar("2024-07-03", "09:30", 13.0),
        _bar("2024-07-03", "12:59", 14.0),
    ]
    df = market.to_frame(rows)
    grid = market.minute_grid(df)
    assert len(grid) == market.FULL_DAY + market.HALF_DAY
    full = market.on_grid(df, grid)
    noon = full.loc["2024-07-02 12:00"]
    assert noon["close"] == 10.0 and noon["volume"] == 0
    context = market.add_context(full, full["close"])
    assert context.loc["2024-07-03 09:30", "prev_close"] == 12.0
    assert context.loc["2024-07-03 12:59", "minutes_left"] == 0


def test_iv_is_yesterdays_value():
    m = synthetic_market(n_days=70)
    bars = m.bars_for("SPY")
    day = m.days()[65]
    assert bars.loc[str(day.date()), "iv"].iloc[0] == pytest.approx(m.iv["SPY"].iloc[64])


def test_iv_uses_the_closest_strike_that_traded():
    day = pd.Timestamp("2024-05-20")
    closes = pd.DataFrame({"X": [100.0]}, index=[day])
    # June 21, 2024 is the third Friday, so the Thursday before it isn't the monthly expiry.
    expiries = {"X": {"2024-06-20": [100.0], "2024-06-21": [95.0, 100.0, 105.0]}}
    price = {k: black_scholes.price(k, 100, 105, 32, 0.4) for k in "CP"}
    asked = []

    def bars(url, contracts, **_):
        asked.extend(contracts)
        return {f"X240621{k}00105000": [{"t": "2024-05-20T04:00:00Z", "c": price[k]}] for k in "CP"}

    iv = market.measure_iv(bars, closes, expiries, {})
    assert iv.at[day, "X"] == pytest.approx(0.4, abs=0.001)
    assert all("240621" in c for c in asked)


def test_stock_is_used_only_after_its_last_split():
    rows = [_bar("2024-06-07", "09:30", 1200), _bar("2024-06-07", "15:59", 1200)]
    rows += [_bar("2024-06-10", "09:30", 120), _bar("2024-06-11", "09:30", 121)]
    assert market.after_last_split(market.to_frame(rows)) == pd.Timestamp("2024-06-10")


class FakeAlpaca:
    """Answers option bar requests and counts them."""

    def __init__(self, bars):
        self._bars, self.calls = bars, 0

    def bars(self, url, symbols, **params):
        self.calls += 1
        return {s: self._bars[s] for s in symbols if s in self._bars}


def test_option_prices_are_asked_for_once(tmp_path):
    name = "SPY240315C00510000"
    bars = [_bar("2024-03-08", "10:03", 7.5), _bar("2024-03-08", "10:30", 8.0)]
    client = FakeAlpaca({name: bars})
    quotes = Quotes(client, tmp_path / "q.db")
    at = pd.Timestamp("2024-03-08 10:00")
    late = pd.Timestamp("2024-03-08 11:00")
    got = quotes.fills([(name, at), (name, late)])
    assert got[name, at] == (7.5, 7.5, 7.5)  # the first trade after 10:00
    assert got[name, late] is None  # nothing traded within 15 minutes
    assert client.calls == 1
    again = Quotes(None, tmp_path / "q.db")  # no client: everything must be saved
    assert again.fills([(name, at), (name, late)]) == got
    with pytest.raises(RuntimeError):
        again.fills([(name, pd.Timestamp("2024-03-08 12:00"))])


def test_requests_stay_out_of_the_last_15_minutes():
    now = datetime(2026, 12, 24, 16, 0, tzinfo=UTC)
    assert before_the_delay("2026-12-24", now) == "2026-12-24T15:44:00Z"
    assert before_the_delay("2026-12-23", now) == "2026-12-23T23:59:59Z"
    assert before_the_delay("2024-03-08T15:15:00Z", now) == "2024-03-08T15:15:00Z"


# The checks a strategy goes through


def test_baselines_pass(fake):
    for f in BASELINES.glob("[a-z]*.py"):
        result = evaluate_candidate(f.read_text(encoding="utf-8"), fake)
        assert result.ok, (f.stem, result.stage, result.error)
        assert result.positions.structure in STRUCTURES


def test_settings_are_read_without_running_the_code():
    assert read_settings(HEAD + "    pass\n") == ("long_call", 7)
    for bad in ('"naked_call"', "pick()"):
        with pytest.raises(ContractError):
            read_settings(HEAD.replace('"long_call"', bad) + "    pass\n")
    with pytest.raises(ContractError):
        read_settings(HEAD.replace("= 7", "= 90") + "    pass\n")


@pytest.mark.parametrize(
    "body, stage, words",
    [
        # reads the day's last price before the day is over
        (
            "    last = bars['close'].groupby(bars.index.normalize()).transform('last')\n"
            "    return (last > bars['day_open']).astype(float)\n",
            "lookahead",
            "earlier signal",
        ),
        ("    return (bars['close'].shift(-1) > 1).astype(float)\n", "lookahead", "future"),
        # needs 40 days of history; the live program loads 20
        (
            "    slow = bars['close'].rolling(40 * 390, min_periods=1).mean()\n"
            "    return (bars['close'] > slow).astype(float)\n",
            "contract",
            "20 days",
        ),
        (
            "    up = bars['close'] > bars['open']\n    return up.astype(float)\n",
            "contract",
            "per week",
        ),
        ("    return bars['close'] * 0 + 0.5\n", "contract", "0.0 or 1.0"),
        ("    return bars['nope']\n", "sandbox", "nope"),
        ("    return open('x')\n", "static", "static check"),
    ],
)
def test_bad_strategies_are_stopped(fake, body, stage, words):
    result = evaluate_candidate(HEAD + body, fake)
    assert not result.ok and result.stage == stage and words in result.error


# The backtest, worked out by hand


class FixedQuotes:
    """Every contract trades at the price set for the minute, or the last one before it."""

    def __init__(self, prices):
        self.prices = pd.Series(prices).sort_index()

    def fills(self, wanted):
        out = {}
        for contract, minute in wanted:
            p = self.prices.asof(minute)
            out[contract, minute] = None if pd.isna(p) else (p, p, p)
        return out

    def closes(self, spans):
        def last_price(day):
            return self.prices.asof(day + pd.Timedelta(hours=16))

        return {
            c: {d: p for d in pd.date_range(a, b) if not pd.isna(p := last_price(d))}
            for c, (a, b) in spans.items()
        }


def _tiny(prices, stock=100.0, days=3):
    index = pd.DatetimeIndex(
        np.concatenate(
            [
                pd.date_range(d + market.OPEN, periods=market.FULL_DAY, freq="min")
                for d in pd.bdate_range("2024-03-04", periods=days)
            ]
        )
    )
    table = pd.DataFrame(dict.fromkeys(market.FIELDS, stock), index=index)
    expiries = {"SPY": {"2024-03-15": [95.0, 100.0, 105.0]}}
    quotes = FixedQuotes({pd.Timestamp(k): v for k, v in prices.items()})
    return market.OptionsMarket({"SPY": table}, expiries, pd.DataFrame(), quotes)


def _signal(m, *spans):
    s = pd.Series(0.0, index=m.index)
    for a, b in spans:
        s[(s.index >= a) & (s.index < b)] = 1.0
    return s


def test_a_winning_call_adds_up():
    m = _tiny({"2024-03-04 09:30": 2.0, "2024-03-05 10:00": 3.0})
    on = _signal(m, ("2024-03-04 10:00", "2024-03-05 11:00"))
    sim = backtest.simulate(Signals({"SPY": on}, "long_call", 7), m)
    [t] = sim.trades
    assert t.contracts == [Contract("SPY", "2024-03-15", "C", 100.0)]
    assert t.opened == pd.Timestamp("2024-03-04 10:01")  # the minute after the signal
    assert t.closed == pd.Timestamp("2024-03-05 11:01")
    paid, got = 2.0 * 1.01, 3.0 * 0.99  # 1% worse than the last trade each way
    assert t.qty == int(12_500 * 0.05 // (paid * 100))
    profit = ((got - paid) * 100 - 2 * backtest.FEE) * t.qty
    assert (1 + sim.daily).prod() * 12_500 == pytest.approx(12_500 + profit)


def test_the_unseen_months_start_with_fresh_money(monkeypatch):
    monkeypatch.setattr(backtest, "POSITION_SHARE", 0.2)  # a loss big enough to matter
    m = _tiny({"2024-03-04 09:30": 2.0, "2024-03-05 10:00": 0.0, "2024-03-06 10:00": 2.0}, days=6)
    m.expiries["SPY"]["2024-04-19"] = [100.0]
    m.minutes["AAPL"] = m.minutes["SPY"]
    m.expiries["AAPL"] = m.expiries["SPY"]
    lost = _signal(m, ("2024-03-04 10:00", "2024-03-05 11:00"))
    later = _signal(m, ("2024-03-07 10:00", "2024-03-07 12:00"))
    signals = Signals({"SPY": lost, "AAPL": later}, "long_call", 7)
    carried = backtest.simulate(signals, m)
    fresh = backtest.simulate(signals, m, restart=pd.Timestamp("2024-03-07"))
    paid = 2.0 * 1.01 * 100
    left = 12_500 * (1 + carried.daily.loc[:"2024-03-06"]).prod()
    assert left < 10_100
    assert carried.trades[1].qty == int(left * 0.2 // paid)
    assert fresh.trades[1].qty == int(12_500 * 0.2 // paid)


def test_the_benchmark_leaves_out_stock_splits():
    m = _tiny({}, days=4)
    split = m.minutes["SPY"].copy()
    split.loc["2024-03-06":] = 10.0  # each share became ten
    m.minutes["NVDA"] = split
    m.first["NVDA"] = pd.Timestamp("2024-03-06")
    assert DESK.benchmark(m, m.days()).total_return == 0


def test_after_a_loss_the_stock_is_off_limits_for_30_days():
    m = _tiny({"2024-03-04 09:30": 2.0, "2024-03-05 10:00": 1.0}, days=40)
    m.expiries["SPY"] |= {"2024-04-19": [100.0], "2024-03-28": [100.0]}
    on = _signal(
        m,
        ("2024-03-04 10:00", "2024-03-05 11:00"),
        ("2024-03-06 10:00", "2024-03-06 12:00"),
        ("2024-04-05 10:00", "2024-04-05 12:00"),
    )
    sim = backtest.simulate(Signals({"SPY": on}, "long_call", 7), m)
    assert [str(t.opened.date()) for t in sim.trades] == ["2024-03-04", "2024-04-05"]
    assert sim.skipped == {"wash sale rule": 1}


def test_only_strikes_that_traded_the_day_before_are_picked():
    m = _tiny({"2024-03-04 09:30": 2.0})
    m.quotes.closes = lambda spans: {
        c: {pd.Timestamp("2024-03-04"): 2.0} if c.endswith("00105000") else {} for c in spans
    }
    on = _signal(m, ("2024-03-05 10:00", "2024-03-05 11:00"))
    trades, _ = backtest.plan_trades(Signals({"SPY": on}, "long_call", 7), m)
    assert [t.contracts[0].strike for t in trades] == [105.0]  # 100 is closer but didn't trade


def test_positions_close_at_3_pm_on_the_last_day():
    m = _tiny({"2024-03-04 09:30": 2.0}, days=15)
    sim = backtest.simulate(
        Signals({"SPY": _signal(m, ("2024-03-06 10:00", "2024-03-20 10:00"))}, "long_call", 7), m
    )
    assert sim.trades[0].closed == pd.Timestamp("2024-03-15 15:00")


def test_no_trade_no_position_and_no_cash_no_position():
    m = _tiny({"2024-03-05 10:00": 2.0})
    on = _signal(m, ("2024-03-04 10:00", "2024-03-04 11:00"))
    sim = backtest.simulate(Signals({"SPY": on}, "long_call", 7), m)
    assert not sim.trades and sim.skipped == {"didn't trade in time": 1}
    pricey = _tiny({"2024-03-04 09:30": 2.0}, stock=500.0)
    pricey.expiries["SPY"]["2024-03-15"] = [500.0]
    on = _signal(pricey, ("2024-03-04 10:00", "2024-03-04 11:00"))
    sim = backtest.simulate(Signals({"SPY": on}, "covered_call", 7), pricey)
    assert not sim.trades and sim.skipped == {"not enough cash": 1}


def test_how_many():
    assert backtest.how_many(200, 12_500, 12_500) == 3  # a twentieth of the money
    assert backtest.how_many(4_000, 12_500, 12_500) == 1  # more than that, but it fits
    assert backtest.how_many(4_000, 12_500, 3_000) == 0


def test_saved_minutes_come_back_the_same_and_are_topped_up(tmp_path):
    """Prices are kept as compressed text, and only days that aren't saved yet are asked for."""
    times = pd.date_range("2024-02-01 09:30", periods=390, freq="min").append(
        [pd.date_range(f"2024-02-0{d} 09:30", periods=390, freq="min") for d in (2, 5)]
    )
    prices = pd.Series(100 + np.arange(len(times)) * 0.0137, index=times)
    asked = []

    class Client:
        def bars(self, url, symbols, *, start, end, **_):
            asked.append((symbols[0], start))
            part = prices[(prices.index >= start) & (prices.index < end)]
            stamps = part.index.tz_localize("America/New_York").tz_convert("UTC")
            rows = [
                {"t": t.isoformat(), "o": p, "h": p + 1, "l": p - 1, "c": p, "v": 100}
                for t, p in zip(stamps, part, strict=True)
            ]
            return {symbols[0]: rows}

    def load(client, day):
        now = pd.Timestamp(f"2024-02-{day:02} 21:30", tz="UTC").to_pydatetime()
        return market.load_minutes(client, tmp_path, ("SPY", "AAA"), now=now)[0]

    first = load(Client(), 2)
    assert asked == [("SPY", "2024-02-01"), ("AAA", "2024-02-01")]
    again = load(None, 2)  # from the saved files alone
    for symbol in first:
        pd.testing.assert_frame_equal(again[symbol], first[symbol])
    assert not list(tmp_path.glob("*.pkl"))

    asked.clear()
    topped_up = load(Client(), 5)
    assert asked == [("SPY", "2024-02-03"), ("AAA", "2024-02-03")]
    assert len(topped_up["AAA"]) == 3 * 390
    assert topped_up["AAA"].loc["2024-02-05 15:59", "close"] == pytest.approx(prices.iloc[-1], 1e-6)
    before = topped_up["SPY"].loc[:"2024-02-02 23:59"]
    pd.testing.assert_frame_equal(before, first["SPY"], check_freq=False)
