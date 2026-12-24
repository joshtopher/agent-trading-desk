"""Replay a Big bets strategy on real option prices.

Every day at the entry time (10:00 AM unless told otherwise):
1. Take the stock with the highest score that isn't already bet on or blocked.
2. Pick real contracts from the stock's price then, among those that traded the day before.
3. Pay the average price of the next 15 minutes, plus the gap between buyers and sellers.
4. Sell at SELL_AT times the cost if the option gets there, else at 2:45 PM on the last day.

Past prices are trades, not offers, so the gap is an estimate, and a wide one: at least 2 cents a
share each way. A bet nobody could have made (no trades in those 15 minutes, or an option under
$0.05) isn't counted, and no bet buys more than a fifth of what was traded then.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from trading.core.metrics import HOLDOUT_DAYS, split_index
from trading.options.bigbets.days import day_tables, half_hours
from trading.options.bigbets.prices import BetPrices
from trading.options.bigbets.strategies.interface import Settings
from trading.options.engine.backtest import FEE, WASH_DAYS, _strikes_to_pick_from
from trading.options.engine.market import OptionsMarket
from trading.options.structures import CONTRACT, Contract, Leg, Structure, pick_contracts

START_MONEY = 12_500.0
MIN_PRICE = 0.05  # dollars a share; cheaper options are left out
GAP = 0.03  # half the gap between buyers and sellers, as a share of the price...
MIN_GAP = 0.02  # ...and never less than this many dollars a share
MOST_OF_TRADED = 0.2
NEAR_MISS = 0.01  # an offer to sell fills only when the price goes this far past it
ENTRY = pd.Timedelta(hours=10)
WINDOW = pd.Timedelta(minutes=15)
CLOSING_GAP = pd.Timedelta(minutes=75)  # the last sale is this long before the market closes
CHOICES = 3  # stocks looked at each day, best score first
WORTHLESS = -0.95  # a bet that lost this much or more went to zero, near enough


def buy_price(last: float) -> float:
    return last + max(last * GAP, MIN_GAP)


def sell_price(last: float) -> float:
    return max(last - max(last * GAP, MIN_GAP), 0.0)


def structure_for(settings: Settings) -> Structure:
    legs = tuple(
        Leg(kind, 1, settings.distance if kind == "C" else -settings.distance)
        for kind in settings.kinds
    )
    return Structure("big_bet", legs, "a big move", "what it paid")


def contracts_to_buy(stake: float, price: float) -> int:
    """How many contracts this much money buys. One costs 100 times the price."""
    return int(stake // (price * CONTRACT + FEE))


@dataclass(eq=False)
class Bet:
    symbol: str
    opened: pd.Timestamp
    contracts: list[Contract]
    closed: pd.Timestamp
    prices_in: list[float] = field(default_factory=list)
    prices_out: list[float] = field(default_factory=list)
    marks: pd.Series | None = None  # what one unit was last worth, over time
    most: int = 0  # units the market could have sold us
    qty: int = 0
    reached: bool = False  # sold at SELL_AT

    @property
    def paid(self) -> float:
        return sum(p * CONTRACT + FEE for p in self.prices_in)

    @property
    def back(self) -> float:
        return sum(max(p * CONTRACT - FEE, 0.0) for p in self.prices_out)

    @property
    def gain(self) -> float:
        """Profit per dollar bet: -1 lost it all, 9 made ten times the money."""
        return self.back / self.paid - 1

    @property
    def profit(self) -> float:
        return (self.back - self.paid) * self.qty


@dataclass
class Result:
    daily: pd.Series  # its money at each day's end
    bets: list[Bet]
    skipped: dict[str, int]


class BetMarket:
    """The options market plus what Big bets needs on top."""

    def __init__(self, market: OptionsMarket, prices: BetPrices):
        self.market = market
        self.prices = prices
        half = {}
        for symbol, table in market.minutes.items():
            first = market.first.get(symbol, table.index[0])
            half[symbol] = half_hours(table[table.index >= first])
        self.tables = day_tables(half, market.iv)
        self.days = market.days()
        self.train, self.unseen = split_index(self.days, HOLDOUT_DAYS)

    def ends(self, day: pd.Timestamp) -> pd.Timestamp:
        """When that day's trading stopped."""
        today = self.market.index[self.market.index.normalize() == day]
        return today[-1] + pd.Timedelta(minutes=1)


def plan(settings: Settings, scores: dict[str, pd.Series], bets: BetMarket, entry=ENTRY):
    """({day: possible bets, best score first}, reasons for skipped ones)."""
    market, days = bets.market, bets.days
    structure = structure_for(settings)
    board = pd.DataFrame(scores).reindex(days)
    skipped: dict[str, int] = {}
    minutes = {s: t["open"] for s, t in market.minutes.items()}
    ends = {d: bets.ends(d) for d in days}
    found = []
    for day, row in board.iterrows():
        opened = day + entry
        if opened >= ends[day] - CLOSING_GAP:
            continue  # a half day that is over too soon
        for symbol in row.dropna().sort_values(ascending=False, kind="stable").index[:CHOICES]:
            expiry = market.expiry_for(symbol, day, settings.days_to_expiry)
            if expiry is None:
                skipped["no expiry listed"] = skipped.get("no expiry listed", 0) + 1
                continue
            last = pd.Timestamp(expiry)
            if settings.hold_days is not None:
                later = days[days >= day][settings.hold_days : settings.hold_days + 1]
                last = min(last, later[0]) if len(later) else last
            known = days[days <= last]
            closed = ends.get(last, last + pd.Timedelta(hours=16)) - CLOSING_GAP
            if last not in ends and last <= days[-1]:  # an expiry on a holiday
                closed = ends[known[-1]] - CLOSING_GAP
            bet = Bet(symbol, opened, [], closed)
            left = (pd.Timestamp(expiry) - day).days
            price = float(minutes[symbol].at[opened])
            found.append((bet, price, market.volatility(symbol, day), expiry, left))
    choices = _strikes_to_pick_from(structure, found, market) if found else []
    by_day: dict[pd.Timestamp, list[Bet]] = {}
    for (bet, price, volatility, expiry, left), strikes in zip(found, choices, strict=True):
        picked = pick_contracts(structure, bet.symbol, price, volatility, expiry, left, strikes)
        if picked is None:
            skipped["nobody trades that option"] = skipped.get("nobody trades that option", 0) + 1
            continue
        bet.contracts = picked
        by_day.setdefault(bet.opened.normalize(), []).append(bet)
    return by_day, skipped


def price_bets(by_day, settings: Settings, bets: BetMarket, skipped) -> dict:
    """Fill in what each possible bet would have cost and brought. Drops the impossible ones."""
    newest = bets.days[-1]
    spans: dict[str, tuple] = {}
    for bet in (b for day in by_day.values() for b in day):
        for c in bet.contracts:
            a, b = bet.opened.normalize(), min(bet.closed.normalize(), newest)
            first, last = spans.get(c.symbol, (a, b))
            spans[c.symbol] = (min(first, a), max(last, b))
    paths = bets.prices.paths(spans) if spans else {}
    out = {}
    for day, choices in by_day.items():
        kept = []
        for bet in choices:
            why = _price(bet, [paths[c.symbol] for c in bet.contracts], settings, bets)
            if why:
                skipped[why] = skipped.get(why, 0) + 1
            else:
                kept.append(bet)
        if kept:
            out[day] = kept
    return out


def _price(bet: Bet, paths, settings: Settings, bets: BetMarket) -> str:
    entries = [p[(p.index >= bet.opened) & (p.index < bet.opened + WINDOW)] for p in paths]
    if any(e.empty for e in entries):
        return "nobody traded it in time"
    traded = [float(e["price"].iloc[0]) for e in entries]
    if min(traded) < MIN_PRICE:
        return "cheaper than $0.05"
    bet.most = int(min(e["volume"].iloc[0] for e in entries) * MOST_OF_TRADED)
    if bet.most < 1:
        return "too few traded"
    bet.prices_in = [buy_price(p) for p in traded]
    later = [p[(p.index >= bet.opened + WINDOW) & (p.index < bet.closed)] for p in paths]
    bet.marks = _worth(later)
    if settings.sell_at is not None:
        _sell_early(bet, later, settings.sell_at)
    if not bet.reached and bet.closed <= bets.days[-1] + pd.Timedelta(days=1):
        bet.prices_out = [
            _last_price(c, p, bet.closed, bets.market)
            for c, p in zip(bet.contracts, paths, strict=True)
        ]
    return ""


def _worth(paths) -> pd.Series:
    table = pd.concat([p["price"].map(sell_price) for p in paths], axis=1).sort_index()
    return table.ffill().sum(axis=1) * CONTRACT


def _sell_early(bet: Bet, later, sell_at: float) -> None:
    """Sell everything when the bet is worth sell_at times its cost. One option: an offer that
    waits at that price. Two: when their 15-minute averages together get there."""
    target = sum(bet.prices_in) * sell_at
    if len(later) == 1:
        hits = later[0][later[0]["high"] >= target * (1 + NEAR_MISS)]
        prices = [target]
    else:
        table = pd.concat([p["price"].map(sell_price) for p in later], axis=1).sort_index().ffill()
        hits = table[table.fillna(0.0).sum(axis=1) >= target]
        prices = list(hits.iloc[0].fillna(0.0)) if len(hits) else []
    if len(hits):
        bet.reached, bet.closed, bet.prices_out = True, hits.index[0], prices


def _last_price(c: Contract, path: pd.DataFrame, when: pd.Timestamp, market: OptionsMarket):
    """What it sells for at the end. With no trades then, only what exercising it would give."""
    final = path[(path.index >= when) & (path.index < when + 2 * WINDOW)]
    if len(final):
        return sell_price(float(final["price"].iloc[0]))
    stock = market.minutes[c.stock]["close"]
    return sell_price(c.worth_at_expiry(float(stock.asof(when))))


def replay(by_day, settings: Settings, days, money: float = START_MONEY, skip=()) -> Result:
    """Bet through these days, starting with `money`. `skip`: bets to leave out."""
    cash, done, skipped = money, [], {}
    held: list[Bet] = []
    blocked: dict[str, pd.Timestamp] = {}
    daily = {}

    def close_until(moment):
        nonlocal cash
        for bet in sorted((b for b in held if b.prices_out), key=lambda b: b.closed):
            if bet.closed <= moment:
                cash += bet.back * bet.qty
                held.remove(bet)
                if bet.profit < 0:
                    blocked[bet.symbol] = bet.closed + WASH_DAYS

    for day in days:
        for bet in by_day.get(day, []):
            close_until(bet.opened)
            if any(bet is s for s in skip):
                break  # the day's bet is taken away, not swapped for another
            if any(h.symbol == bet.symbol for h in held):
                continue
            if bet.opened < blocked.get(bet.symbol, bet.opened):
                skipped["wash sale rule"] = skipped.get("wash sale rule", 0) + 1
                continue
            worth = cash + sum(_mark(h, bet.opened) * h.qty for h in held)
            stake = min(worth * settings.share, cash)
            qty = min(int(stake // bet.paid), bet.most)
            if qty < 1:
                skipped["not enough money left"] = skipped.get("not enough money left", 0) + 1
                continue
            bet = _copy(bet, qty)
            cash -= bet.paid * qty
            held.append(bet)
            done.append(bet)
            break
        close_until(day + pd.Timedelta(days=1))
        daily[day] = cash + sum(_mark(h, day + pd.Timedelta(days=1)) * h.qty for h in held)
    return Result(pd.Series(daily, dtype=float), done, skipped)


def _copy(bet: Bet, qty: int) -> Bet:
    new = Bet(**{**bet.__dict__, "qty": qty})
    new.source = bet
    return new


def _mark(bet: Bet, moment: pd.Timestamp) -> float:
    if bet.marks is None or bet.marks.empty:
        return bet.paid
    known = bet.marks[bet.marks.index < moment]
    return float(known.iloc[-1]) if len(known) else bet.paid


def report(by_day, settings: Settings, days, money: float = START_MONEY) -> tuple[dict, Result]:
    """The honest numbers: what it made, how much of that was one lucky bet, how many bets went
    to zero, and what's left without the best one."""
    result = replay(by_day, settings, days, money)
    closed = [b for b in result.bets if b.prices_out]
    out = {
        "start": money,
        "end": round(float(result.daily.iloc[-1]), 2) if len(result.daily) else money,
        "bets": len(result.bets),
        "won": sum(b.gain > 0 for b in closed),
        "to_zero": sum(b.gain <= WORTHLESS for b in closed),
        "still_open": len(result.bets) - len(closed),
        "lowest": round(float(result.daily.min()), 2) if len(result.daily) else money,
        "average_gain": round(sum(b.gain for b in closed) / len(closed), 3) if closed else 0.0,
        "skipped": result.skipped,
    }
    wins = [b for b in closed if b.profit > 0]
    if wins:
        best = max(wins, key=lambda b: b.profit)
        without = replay(by_day, settings, days, money, skip=(best.source,))
        out["best"] = {
            "symbol": best.symbol,
            "day": best.opened.strftime("%Y-%m-%d"),
            "times": round(best.gain + 1, 1),
            "profit": round(best.profit, 2),
            "share_of_wins": round(best.profit / sum(b.profit for b in wins), 3),
        }
        out["end_without_best"] = round(float(without.daily.iloc[-1]), 2)
        out["highest_times"] = round(max(b.gain for b in closed) + 1, 1)
    return out, result


def test(settings: Settings, scores, bets: BetMarket, entry=ENTRY):
    """(training report, unseen report, unseen result, skipped). Each starts with fresh money."""
    by_day, skipped = plan(settings, scores, bets, entry)
    by_day = price_bets(by_day, settings, bets, skipped)
    early, _ = report(by_day, settings, bets.train)
    late, result = report(by_day, settings, bets.unseen)
    return early, late, result, skipped


def holding(bets: BetMarket, days, money: float = START_MONEY) -> float:
    """What the money would be after buying all the stocks and keeping them."""
    gains = bets.market.closes().pct_change()
    for symbol, first in bets.market.first.items():
        gains.loc[:first, symbol] = float("nan")
    daily = gains.mean(axis=1).fillna(0.0).loc[days]
    return round(float(money * (1 + daily).prod()), 2)


MIN_BETS = 10


def verdict(unseen: dict, hold: float) -> tuple[bool, str]:
    """Big bets has one rule: make more money on the unseen months than keeping the stocks. No
    limit on how far it may fall."""
    if unseen["bets"] < MIN_BETS:
        return False, f"only {unseen['bets']} bets in 6 months, needs {MIN_BETS}"
    if unseen["end"] <= hold:
        return (
            False,
            f"${unseen['start']:,.0f} became ${unseen['end']:,.0f}; keeping the stocks "
            f"made it ${hold:,.0f}",
        )
    return True, ""
