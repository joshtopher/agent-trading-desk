"""Trade strategies from the steady options group on trial, in the options PAPER account.
free_run.py runs this once a minute while the market is open.

A trial is a strategy that didn't pass every check, trading anyway because Josh asked for it. They
are listed in runs/options/trials.json, each with its own money and a stop: the share of that
money it may lose before it closes everything and never trades again.

The rules are the backtest's: open where a signal just turned on, close where it turns off or at
3 PM on the expiry day, one position per stock, a twentieth of the money or one unit. A run that
starts late may still open a position whose signal turned on earlier the same day or in the last
hour of the day before. Positions backed by shares are opened in two steps, shares first, so a
sold call is always covered.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from trading.core.paths import Paths
from trading.options.engine.backtest import LAST_HOUR, how_many
from trading.options.engine.evaluate import pack, run_tables
from trading.options.live.feed import _new_york
from trading.options.live.orders import (
    Broker,
    Order,
    busy_stocks,
    is_option,
    name_of,
    next_try,
    stock_of,
    tick,
)
from trading.options.strategies.interface import read_settings
from trading.options.structures import CONTRACT, STRUCTURES, Contract, money_needed, pick_contracts

GROUP = "trial"
STRATEGIES = Path("trading/options/strategies/candidates")
KINDS = ("long_call", "long_put", "covered_call")  # the ones this program knows how to trade
TRIES = 5  # orders that may end without filling before a position is given up
TIMEOUT_S = 30
LATE = pd.Timedelta(hours=1)  # signals from this long before the last close still count


@dataclass
class Player:
    name: str
    code: str
    structure: str
    days_out: int
    money: float
    stop: float  # the share of its money it may lose
    since: str


@dataclass
class Holding:
    """One position, rebuilt from its orders."""

    strategy: str
    key: str  # stock and the day it was opened, like BAC-20261228
    orders: list[Order] = field(default_factory=list)
    assigned: float = 0.0  # cash from shares the option's buyer took at the end

    @property
    def symbol(self) -> str:
        return self.key.split("-")[0]

    @property
    def opened(self) -> pd.Timestamp:
        return self.orders[0].at

    def held(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for o in self.orders:
            if o.filled:
                out[o.symbol] = out.get(o.symbol, 0) + (o.filled if o.side == "buy" else -o.filled)
        return {s: q for s, q in out.items() if q}

    @property
    def contract(self) -> str | None:
        """The option it trades, once an order for it has filled."""
        return next((o.symbol for o in self.orders if is_option(o.symbol) and o.filled), None)

    @property
    def expiry(self) -> pd.Timestamp | None:
        return pd.Timestamp(Contract.parse(self.contract).expiry) if self.contract else None

    @property
    def cash(self) -> float:
        return sum(o.cash for o in self.orders) + self.assigned

    @property
    def closing(self) -> bool:
        return any(o.step.startswith(("close", "sharesout")) for o in self.orders)


def load_trials(paths: Paths) -> list[Player]:
    file = paths.runs / "trials.json"
    if not file.exists():
        return []
    out = []
    for row in json.loads(file.read_text("utf-8"))["strategies"]:
        code = (paths.root / STRATEGIES / f"{row['name']}.py").read_text("utf-8")
        structure, days_out = read_settings(code)
        if structure not in KINDS:
            raise ValueError(f"{row['name']}: this program can't trade a {structure}")
        out.append(
            Player(
                row["name"],
                code,
                structure,
                days_out,
                float(row["money"]),
                float(row["stop"]),
                row["since"],
            )
        )
    return out


class TrialDesk:
    def __init__(self, players, feed, broker: Broker, read, shares, days):
        self.players = players
        self.feed = feed
        self.broker = broker
        self.read = read  # () -> every order of ours at the broker
        self.shares = shares  # () -> {stock: shares in the account}
        self.days = days  # trading days
        self.log: list[str] = []

    # ---------- what's there ----------

    def holdings(self, orders: list[Order], today: pd.Timestamp) -> list[Holding]:
        """Every position ever opened, with the ones that ended at an expiry settled."""
        found: dict[tuple, Holding] = {}
        for o in orders:
            if o.group == GROUP:
                h = found.setdefault((o.strategy, o.key), Holding(o.strategy, o.key))
                h.orders.append(o)
        account = None
        for h in found.values():
            held = h.held()
            shares, calls = held.get(h.symbol, 0), held.get(h.contract, 0) if h.contract else 0
            if shares and calls < 0 and h.expiry < today:
                # The sold call ended while we held it. If the shares are gone, its buyer took
                # them at the strike.
                account = self.shares() if account is None else account
                if account.get(h.symbol, 0) < shares:
                    h.assigned = shares * Contract.parse(h.contract).strike
        return list(found.values())

    @staticmethod
    def left(h: Holding, today: pd.Timestamp) -> dict[str, int]:
        """What a position still holds."""
        if h.assigned:
            return {}
        return {
            s: q
            for s, q in h.held().items()
            if not is_option(s) or pd.Timestamp(Contract.parse(s).expiry) >= today
        }

    def value(self, player: Player, holdings: list[Holding], today, quotes, stocks) -> float:
        """The strategy's money now, with open positions at what they'd bring in."""
        total = player.money
        for h in holdings:
            if h.strategy != player.name:
                continue
            total += h.cash
            for s, q in self.left(h, today).items():
                if not is_option(s):
                    total += q * stocks.get(s, 0.0)
                elif s in quotes:
                    total += q * quotes[s][0 if q > 0 else 1] * CONTRACT
                else:  # no price right now: count it at what was paid
                    total += sum(
                        (o.filled if o.side == "buy" else -o.filled) * o.price * CONTRACT
                        for o in h.orders
                        if o.symbol == s
                    )
        return total

    # ---------- one look ----------

    def look(self, now: datetime) -> None:
        """Move every position one step towards what its strategy wants. Safe to repeat."""
        clock = _new_york(now)
        today = clock.normalize()
        tables = self.feed.tables()
        stocks = {s: float(t["close"].iloc[-1]) for s, t in tables.items()}
        packed = {s: pack(t) for s, t in tables.items()}
        orders = self.read()
        holdings = self.holdings(orders, today)
        quotes = self.feed.quotes(
            sorted({s for h in holdings for s in self.left(h, today) if is_option(s)}), now
        )
        known = {p.name for p in self.players}
        for h in holdings:
            if h.strategy not in known and self.left(h, today):
                self._close(h, today, now, "left the trial")
        for player in self.players:
            mine = [h for h in holdings if h.strategy == player.name]
            stopped = any("stopout" in o.step for h in mine for o in h.orders)
            if not stopped:
                worth = self.value(player, holdings, today, quotes, stocks)
                stopped = worth <= player.money * (1 - player.stop)
                if stopped:
                    self._say(f"{player.name}: lost {player.stop:.0%} of its money, so it stops")
            raw, failure = run_tables(player.code, packed, TIMEOUT_S)
            if failure:
                self._say(f"{player.name}: its code failed: {str(failure.error)[-200:]}")
                continue
            for symbol, table in tables.items():
                signal = pd.Series(raw[symbol], index=table.index)
                h = next(
                    (
                        x
                        for x in mine
                        if x.symbol == symbol
                        and (self.left(x, today) or any(not o.over for o in x.orders))
                    ),
                    None,
                )
                if h:
                    self._follow(player, h, signal, clock, stopped, stocks, now)
                elif signal.iloc[-1] == 1.0 and not stopped:
                    self._start(player, symbol, signal, mine, stocks, now)

    def _follow(self, player, h: Holding, signal, clock, stopped, stocks, now) -> None:
        today = clock.normalize()
        if h.expiry is not None and clock >= h.expiry + LAST_HOUR:
            why = "last day"
        elif stopped:
            why = "stopped"
        elif signal.iloc[-1] != 1.0:
            why = "signal turned off"
        elif h.closing:
            why = "still closing"
        else:
            self._finish_opening(player, h, stocks, today, now)
            return
        self._close(h, today, now, why, stop=stopped)

    # ---------- opening ----------

    def turned_on(self, signal: pd.Series) -> pd.Timestamp:
        """When the signal's current run of ones began."""
        off = signal[signal != 1.0]
        return signal.index[0] if off.empty else signal[signal.index > off.index[-1]].index[0]

    def fresh(self, since: pd.Timestamp, today: pd.Timestamp) -> bool:
        before = [d for d in self.days if d < today]
        last_hour = before[-1] + pd.Timedelta(hours=16) - LATE if before else today
        return since >= last_hour

    def _start(self, player, symbol, signal, mine, stocks, now) -> None:
        clock = _new_york(now)
        today = clock.normalize()
        since = self.turned_on(signal)
        if not self.fresh(since, today):
            return
        key = f"{symbol}-{since:%Y%m%d}"
        earlier = next((h for h in mine if h.key == key), None)
        if earlier and (earlier.held() or earlier.contract or earlier.closing):
            return  # this signal already had its position
        orders = self.read()  # another strategy may have just opened something
        others = [o for o in orders if (o.group, o.strategy, o.key) != (GROUP, player.name, key)]
        if symbol in busy_stocks(others, today):
            return self._say(f"{player.name}: {symbol} is in use, or lost money lately")
        picked = self._pick(player, symbol, stocks[symbol], today, now)
        if picked is None:
            return
        contract, (bid, ask) = picked
        structure = STRUCTURES[player.structure]
        price = ask if structure.legs[0].side > 0 else bid
        needed = money_needed(structure, [Contract.parse(contract)], [price], stocks[symbol])
        cash = player.money + sum(h.cash for h in mine)
        qty = how_many(needed, player.money, cash)
        if qty < 1:
            return self._say(f"{player.name}: not enough money for one {symbol} position")
        h = earlier or Holding(player.name, key)
        if structure.shares:
            self._try(h, "shares", symbol, "buy", qty * CONTRACT, None, opening=True)
        else:
            self._try(h, "open", contract, "buy", qty, tick(ask), opening=True)

    def _pick(self, player, symbol, stock, today, now):
        """(contract, its price to sell and buy at) or None."""
        first = (today + pd.Timedelta(days=player.days_out)).strftime("%Y-%m-%d")
        listed = self.feed.expiries(symbol)
        expiry = next((e for e in sorted(listed) if e >= first), None)
        if expiry is None:
            return self._say(f"{player.name}: no expiry listed for {symbol}")
        iv = self.feed.iv[symbol].dropna() if symbol in self.feed.iv else ()
        contracts = pick_contracts(
            STRUCTURES[player.structure],
            symbol,
            stock,
            float(iv.iloc[-1]) if len(iv) else 0.35,
            expiry,
            (pd.Timestamp(expiry) - today).days,
            dict.fromkeys("CP", listed[expiry]),
        )
        name = contracts[0].symbol
        quote = self.feed.quotes([name], now).get(name)
        if quote is None or quote[0] <= 0:
            return self._say(f"{player.name}: no fresh price for {symbol}'s option")
        return name, quote

    def _finish_opening(self, player, h: Holding, stocks, today, now) -> None:
        """Cancel an order that didn't fill within a minute, or sell the call once the shares
        are in."""
        for o in h.orders:
            if not o.over:
                self.broker.cancel(o)
                return
        if not STRUCTURES[player.structure].shares:
            return
        held = h.held()
        uncovered = held.get(h.symbol, 0) // CONTRACT + sum(
            q for s, q in held.items() if is_option(s)
        )
        if uncovered < 1:
            return
        number, _ = next_try(h.orders, "call")
        if number > TRIES:
            return self._close(h, today, now, "nobody bought the call")
        picked = self._pick(player, h.symbol, stocks[h.symbol], today, now)
        if h.contract:  # some were sold already: the rest must match
            quote = self.feed.quotes([h.contract], now).get(h.contract)
            picked = (h.contract, quote) if quote and quote[0] > 0 else None
        if picked:
            contract, (bid, _) = picked
            price = tick(bid, down=True)
            self._try(h, "call", contract, "sell", uncovered, price, opening=True)

    # ---------- closing ----------

    def _close(self, h: Holding, today, now, why: str, *, stop: bool = False) -> None:
        """One step towards holding nothing: options first, then the shares behind them."""
        for o in h.orders:
            if not o.over:
                self.broker.cancel(o)
                return
        held = self.left(h, today)
        options = {s: q for s, q in held.items() if is_option(s)}
        word = "stopout" if stop else "out"
        for contract, qty in options.items():
            quote = self.feed.quotes([contract], now).get(contract)
            side = "sell" if qty > 0 else "buy"
            if h.expiry == today and qty > 0:
                self.broker.dont_exercise(contract)
            if quote is None or quote[0 if qty > 0 else 1] <= 0:
                self._say(f"{h.strategy}: no fresh price to close {contract}")
                continue
            price = tick(quote[0], down=True) if qty > 0 else tick(quote[1])
            self._try(h, f"close{word}", contract, side, abs(qty), price, opening=False, why=why)
        if options:
            return
        if held.get(h.symbol, 0) > 0:
            qty = held[h.symbol]
            self._try(h, f"sharesout{word}", h.symbol, "sell", qty, None, opening=False, why=why)

    def _try(self, h, step, symbol, side, qty, price, *, opening, why="") -> None:
        number, waiting = next_try(h.orders, step)
        if waiting or (opening and number > TRIES):
            return
        name = name_of(GROUP, h.strategy, h.key, f"{step}{number}")
        if self.broker.order(name, symbol, side, qty, price, opening=opening):
            at = f" at ${price:.2f}" if price else ""
            self._say(f"{h.strategy}: {side} {qty} {symbol}{at}{f' ({why})' if why else ''}")

    def _say(self, text: str) -> None:
        self.log.append(text)
        print(text, flush=True)

    # ---------- for the dashboard ----------

    def status(self, now: datetime) -> dict:
        today = _new_york(now).normalize()
        holdings = self.holdings(self.read(), today)
        open_now = [h for h in holdings if self.left(h, today)]
        tables = self.feed.tables() if open_now else {}
        stocks = {s: float(t["close"].iloc[-1]) for s, t in tables.items()}
        quotes = self.feed.quotes(
            sorted({s for h in open_now for s in self.left(h, today) if is_option(s)}), now
        )
        strategies, positions = [], []
        for p in self.players:
            mine = [h for h in holdings if h.strategy == p.name]
            worth = self.value(p, holdings, today, quotes, stocks)
            closed = sum(h.cash for h in mine if not self.left(h, today))
            strategies.append(
                {
                    "name": p.name,
                    "trial": True,
                    "stop": p.stop,
                    "since": p.since,
                    "money": p.money,
                    "trades": sum(bool(h.held() or h.contract) for h in mine),
                    "closed_profit": round(closed, 2),
                    "open_profit": round(worth - p.money - closed, 2),
                    "stopped": any("stopout" in o.step for h in mine for o in h.orders),
                }
            )
            for h in mine:
                left = self.left(h, today)
                if not left:
                    continue
                alone = Player(p.name, "", p.structure, 0, 0.0, 1.0, "")
                contract = h.contract
                positions.append(
                    {
                        "strategy": p.name,
                        "symbol": stock_of(h.symbol),
                        "kind": p.structure,
                        "contracts": [contract] if contract else [],
                        "qty": max(
                            abs(q) // (1 if is_option(s) else CONTRACT) for s, q in left.items()
                        ),
                        "opened": h.opened.strftime("%Y-%m-%d %H:%M"),
                        "expiry": h.expiry.strftime("%Y-%m-%d") if contract else None,
                        "days_left": (h.expiry - today).days if contract else None,
                        "paid": round(-h.cash, 2),
                        "profit": round(self.value(alone, [h], today, quotes, stocks), 2),
                    }
                )
        return {"strategies": strategies, "positions": positions, "log": self.log[-20:]}
