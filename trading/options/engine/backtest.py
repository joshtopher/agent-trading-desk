"""Replay a strategy on real option prices, minute by minute.

For every time a stock's signal turns on:
1. Pick real contracts from the price at that minute, among those that traded the day before.
2. Buy or sell each one at its first trade in the next minutes: bought at that minute's high,
   sold at its low, plus HALF_SPREAD on top, since the past data has trades but no quotes.
3. Close when the signal turns off, or at 3 PM on the expiry day.
If a contract doesn't trade within 15 minutes, the position isn't opened. If it doesn't trade
when closing, the price is estimated with a formula and a worse spread.

The money works like the real sleeve: whole contracts only, and no position opens without the
cash for it. Trades happen in time order across all stocks.

The wash sale rule applies to a stock and all its options together: after a position loses
money, the strategy stays out of that stock for 30 days.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from trading.core import metrics
from trading.core.metrics import BacktestResult
from trading.options.engine import black_scholes
from trading.options.engine.market import OptionsMarket
from trading.options.strategies.interface import Signals
from trading.options.structures import (
    CONTRACT,
    STRUCTURES,
    Contract,
    Structure,
    expected_move,
    money_needed,
    nearest,
    pick_contracts,
)

WASH_DAYS = pd.Timedelta(days=30)
START_MONEY = 12_500.0  # one of 8 equal shares of a $100,000 account
# Each position aims to use a twentieth of the strategy's money. It was a fifth: on the training
# months alone, smaller positions did better or as well in most ideas, with smaller drops.
POSITION_SHARE = 0.05
STRIKES_TO_TRY = 8  # for each leg, the closest strikes to look at
HALF_SPREAD = 0.01  # 1% of the price each way, at least a cent
ESTIMATE_SPREAD = 0.05  # when a price had to be estimated
FEE = 0.04  # exchange and regulator fees per contract each way
SHARE_COST = 0.0002  # cost of trading shares, as a fraction of the price
LAST_HOUR = pd.Timedelta(hours=15)  # close on expiry day at 3 PM New York time


@dataclass(eq=False)
class Trade:
    symbol: str
    contracts: list[Contract]
    opened: pd.Timestamp
    closed: pd.Timestamp
    still_open: bool = False
    stock_in: float = 0.0
    stock_out: float = 0.0
    fills_in: list[float] = field(default_factory=list)
    fills_out: list[float] = field(default_factory=list)
    qty: int = 0
    needed: float = 0.0


@dataclass
class Simulation:
    daily: pd.Series  # the strategy's return each day
    trades: list[Trade]
    skipped: dict[str, int]  # why some signals didn't become positions


def signal_spans(signal: np.ndarray) -> list[tuple[int, int]]:
    """(row the signal turned on, row it turned off) for each run of ones. The end is len()
    when it's still on."""
    on = np.concatenate(([0.0], signal, [0.0]))
    change = np.diff(on)
    return list(zip(np.flatnonzero(change > 0), np.flatnonzero(change < 0), strict=True))


def plan_trades(signals: Signals, market: OptionsMarket) -> tuple[list[Trade], dict[str, int]]:
    """Every position the signals ask for, with its contracts and times, before prices."""
    structure = STRUCTURES[signals.structure]
    index = market.index
    last_row = len(index) - 1
    found, trades, skipped = [], [], {}

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    for symbol, signal in signals.items():
        close = market.minutes[symbol]["close"].to_numpy()
        for on, off in signal_spans(signal.to_numpy()):
            if on >= last_row:
                continue  # turned on in the very last minute: nothing to trade on yet
            opened = index[on + 1]
            day = opened.normalize()
            expiry = market.expiry_for(symbol, day, signals.days_to_expiry)
            if expiry is None:
                skip("no expiry listed")
                continue
            forced = pd.Timestamp(expiry) + LAST_HOUR
            closed = min(index[min(off + 1, last_row)], forced)
            if closed <= opened:
                continue
            still_open = off > last_row and index[last_row] < forced
            t = Trade(symbol, [], opened, closed, still_open)
            days = (pd.Timestamp(expiry) - day).days
            found.append((t, float(close[on]), market.volatility(symbol, day), expiry, days))

    choices = _strikes_to_pick_from(structure, found, market)
    for (t, price, volatility, expiry, days), strikes in zip(found, choices, strict=True):
        t.contracts = pick_contracts(structure, t.symbol, price, volatility, expiry, days, strikes)
        if t.contracts is None:
            skip("strikes too far apart")
        else:
            trades.append(t)
    trades.sort(key=lambda t: (t.opened, t.symbol))
    return trades, skipped


def _strikes_to_pick_from(structure: Structure, found, market: OptionsMarket) -> list[dict]:
    """For each position, the strikes that traded the day before. Alpaca lists every strike an
    expiry ever had, and many were added later or barely trade."""
    days = market.days()
    asked, spans = [], {}
    for t, price, volatility, expiry, left in found:
        listed = market.expiries[t.symbol][expiry]
        at = days.get_loc(t.opened.normalize())
        move = expected_move(price, volatility, left)
        near = {"C": set(), "P": set()}
        for leg in structure.legs:
            near[leg.kind] |= set(nearest(listed, price + leg.distance * move, STRIKES_TO_TRY))
        before = days[at - 1] if at else None  # no day before the first one
        asked.append(
            (
                before,
                near,
                {(k, x): Contract(t.symbol, expiry, k, x).symbol for k in near for x in near[k]},
            )
        )
        if before is not None:
            for name in asked[-1][2].values():
                a, b = spans.get(name, (before, before))
                spans[name] = (min(a, before), max(b, before))
    traded = market.quotes.closes(spans) if spans else {}
    return [
        {
            kind: sorted(
                x for x in near[kind] if before is None or before in traded[names[kind, x]]
            )
            for kind in near
        }
        for before, near, names in asked
    ]


def buy_price(high: float) -> float:
    return high + max(high * HALF_SPREAD, 0.01)


def sell_price(low: float) -> float:
    return max(low - max(low * HALF_SPREAD, 0.01), 0.0)


def simulate(
    signals: Signals,
    market: OptionsMarket,
    money: float = START_MONEY,
    restart: pd.Timestamp | None = None,
) -> Simulation:
    """Replay every day. On the `restart` day the strategy starts over with fresh money, so its
    score from there on doesn't depend on what it won or lost before."""
    structure = STRUCTURES[signals.structure]
    trades, skipped = plan_trades(signals, market)
    wanted = [(c.symbol, t.opened) for t in trades for c in t.contracts]
    wanted += [(c.symbol, t.closed) for t in trades if not t.still_open for c in t.contracts]
    fills = market.quotes.fills(wanted)

    index = market.index
    rows = pd.Series(np.arange(len(index)), index=index)
    priced = []
    for t in trades:
        got = [fills[c.symbol, t.opened] for c in t.contracts]
        if any(f is None for f in got):
            skipped["didn't trade in time"] = skipped.get("didn't trade in time", 0) + 1
            continue
        table = market.minutes[t.symbol]
        t.stock_in = float(table["open"].iloc[rows[t.opened]])
        t.fills_in = [
            buy_price(f[0]) if leg.side > 0 else sell_price(f[1])
            for leg, f in zip(structure.legs, got, strict=True)
        ]
        t.needed = money_needed(structure, t.contracts, t.fills_in, t.stock_in)
        t.stock_out = float(table["open"].iloc[rows.asof(t.closed)])
        if not t.still_open:
            t.fills_out = [
                _exit_price(leg.side, c, fills[c.symbol, t.closed], t, market)
                for leg, c in zip(structure.legs, t.contracts, strict=True)
            ]
        priced.append(t)

    marks = _daily_marks(priced, market)
    closes = market.closes()
    events = [(t.opened, 1, i, t) for i, t in enumerate(priced)]
    events += [(t.closed, 0, i, t) for i, t in enumerate(priced) if not t.still_open]
    events.sort(key=lambda e: e[:3])  # in time order, closing before opening
    cash, held, done, at = money, [], [], 0
    worth = money  # the whole strategy at the last close
    blocked: dict[str, pd.Timestamp] = {}  # stock -> when its wash sale block ends
    daily = {}
    for day in market.days():
        if day == restart:
            for t in held:
                t.still_open = False
            cash, worth, held = money, money, []
        while at < len(events) and events[at][0] < day + pd.Timedelta(days=1):
            _, opening, _, t = events[at]
            at += 1
            if opening:
                if t.opened < blocked.get(t.symbol, t.opened):
                    skipped["wash sale rule"] = skipped.get("wash sale rule", 0) + 1
                    continue
                free = cash - sum(x.needed * x.qty for x in held if _set_aside(x, structure))
                t.qty = how_many(t.needed, worth, free)
                if t.qty < 1:
                    skipped["not enough cash"] = skipped.get("not enough cash", 0) + 1
                    continue
                cash -= _cash(structure, t, t.fills_in, t.stock_in, opening=True)
                held.append(t)
                done.append(t)
            elif t in held:
                back = _cash(structure, t, t.fills_out, t.stock_out, opening=False)
                if back < _cash(structure, t, t.fills_in, t.stock_in, opening=True):
                    blocked[t.symbol] = t.closed + WASH_DAYS
                cash += back
                held.remove(t)
        before = worth
        worth = cash + sum(_value(t, structure, marks, closes, day) for t in held)
        daily[day] = max(worth / before - 1, -1.0) if before > 0 else 0.0
    return Simulation(pd.Series(daily), done, skipped)


def describe(sim: Simulation, structure_name: str) -> str:
    """What happened trade by trade, in a few lines the strategist can learn from."""
    structure = STRUCTURES[structure_name]
    rows = []
    for t in sim.trades:
        if t.still_open or not t.fills_out:
            continue
        paid = _cash(structure, t, t.fills_in, t.stock_in, opening=True)
        back = _cash(structure, t, t.fills_out, t.stock_out, opening=False)
        rows.append(
            {
                "gain": (back - paid) / (t.needed * t.qty),
                "days": (t.closed.normalize() - t.opened.normalize()).days,
                "quarter": str(t.opened.to_period("Q")),
                "stock": t.symbol,
            }
        )
    if not rows:
        return "No trades were closed."
    df = pd.DataFrame(rows)
    won, lost = df[df.gain > 0], df[df.gain <= 0]
    part = lambda by: ", ".join(f"{k} {v:+.0%}" for k, v in df.groupby(by).gain.mean().items())  # noqa: E731
    skipped = ", ".join(f"{why}: {n}" for why, n in sim.skipped.items()) or "none"
    return (
        f"{len(df)} closed trades, {len(won) / len(df):.0%} made money. Gains are a share of the "
        f"most that trade could lose: average {df.gain.mean():+.1%}, "
        f"winners {won.gain.mean():+.0%}, losers {lost.gain.mean():+.0%}. "
        f"Held {df.days.median():.0f} days (middle value).\n"
        f"Average gain by quarter: {part('quarter')}.\nBy stock: {part('stock')}.\n"
        f"Signals that opened nothing: {skipped}."
    )


def how_many(needed: float, worth: float, free: float) -> int:
    """Units to open: a twentieth of the strategy's money, or one if that's too little for one but
    there's cash for it."""
    qty = max(int(POSITION_SHARE * max(worth, 0.0) // needed), 1)
    return min(qty, int(max(free, 0.0) // needed))


def _set_aside(t: Trade, structure: Structure) -> bool:
    """Whether the cash for this position is only set aside, not spent."""
    paid = sum(leg.side * p for leg, p in zip(structure.legs, t.fills_in, strict=True))
    return not structure.shares and paid <= 0


def _cash(structure, t: Trade, prices: list[float], stock: float, *, opening: bool) -> float:
    """Cash paid to open (or received to close), fees included."""
    options = sum(leg.side * p for leg, p in zip(structure.legs, prices, strict=True)) * CONTRACT
    fees = FEE * len(prices)
    shares = structure.shares * stock
    drag = shares * SHARE_COST + fees
    total = (options + shares + drag) if opening else (options + shares - drag)
    return total * t.qty


def _exit_price(side, contract: Contract, fill, t: Trade, market: OptionsMarket) -> float:
    if fill is not None:
        return sell_price(fill[1]) if side > 0 else buy_price(fill[0])
    day = t.closed.normalize()
    fair = black_scholes.price(
        contract.kind,
        t.stock_out,
        contract.strike,
        (pd.Timestamp(contract.expiry) - day).days,
        market.volatility(t.symbol, day),
    )
    worst = max(contract.worth_at_expiry(t.stock_out), 0.0)
    if side > 0:
        return max(fair * (1 - ESTIMATE_SPREAD), worst * (1 - HALF_SPREAD))
    return max(fair, worst) * (1 + ESTIMATE_SPREAD) + 0.01


def _daily_marks(trades: list[Trade], market: OptionsMarket) -> dict:
    """Each contract's last price on the days it's held overnight."""
    spans: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    for t in trades:
        first, last = t.opened.normalize(), t.closed.normalize()
        if first == last and not t.still_open:
            continue
        for c in t.contracts:
            a, b = spans.get(c.symbol, (first, last))
            spans[c.symbol] = (min(a, first), max(b, last))
    return market.quotes.closes(spans) if spans else {}


def _value(t: Trade, structure: Structure, marks, closes: pd.DataFrame, day) -> float:
    """What the open position is worth at this day's close (its last trade, but never less
    than what exercising it would give)."""
    stock = float(closes.at[day, t.symbol])
    total = structure.shares * stock
    for leg, c, paid in zip(structure.legs, t.contracts, t.fills_in, strict=True):
        known = [d for d in marks.get(c.symbol, {}) if t.opened.normalize() <= d <= day]
        last = marks[c.symbol][max(known)] if known else paid
        total += leg.side * max(last, c.worth_at_expiry(stock)) * CONTRACT
    return total * t.qty


def run_backtest(sim: Simulation, period: pd.DatetimeIndex | None = None) -> BacktestResult:
    daily = sim.daily if period is None else sim.daily.loc[period]
    equity = pd.concat([pd.Series([1.0]), (1 + daily).cumprod().reset_index(drop=True)])
    first, last = daily.index[0], daily.index[-1] + pd.Timedelta(days=1)
    return BacktestResult(
        total_return=metrics.total_return(equity),
        sharpe=metrics.sharpe(daily),
        max_drawdown=metrics.max_drawdown(equity),
        trades=sum(first <= t.opened < last for t in sim.trades),
        days=len(daily),
    )
