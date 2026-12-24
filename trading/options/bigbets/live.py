"""Place Big bets in the options PAPER account. trading/options/live/free_run.py runs this once a
minute while the market is open.

Each strategy in runs/bigbets/roster.json makes at most one bet a day, picked with what was known
at 10:00 AM. Between 10:00 AM and 2 PM the first look that can place it, does. A bet waits at the
broker with an offer to sell at its target price, renewed each morning, and is sold at 2:45 PM on
its last day.

It can only buy options and sell what it bought, so a bet can't lose more than it cost.
trading/options/live/orders.py explains why no bet is ever sent twice.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from trading.core.paths import Paths
from trading.options.bigbets.days import day_tables, run_scores
from trading.options.bigbets.engine import (
    CLOSING_GAP,
    ENTRY,
    MIN_PRICE,
    contracts_to_buy,
    structure_for,
)
from trading.options.bigbets.strategies.interface import Settings, read_settings
from trading.options.engine.alpaca_data import (
    OPTION_CONTRACTS,
    OPTION_QUOTES,
    STOCK_BARS,
    AlpacaData,
)
from trading.options.engine.backtest import FEE
from trading.options.engine.market import MARKET, SYMBOLS, to_frame
from trading.options.live.feed import _new_york
from trading.options.live.orders import Order, busy_stocks, name_of, next_try, tick
from trading.options.structures import CONTRACT, Contract, pick_contracts

GROUP = "bigbet"
STRATEGIES = Path("trading/options/bigbets/strategies/trading")
FIRST_ENTRY = ENTRY + pd.Timedelta(minutes=2)  # the prices up to 10:00 take a moment to arrive
LAST_ENTRY = pd.Timedelta(hours=14)
QUOTE_AGE_S = 120  # quiet options go a while without a new price
TRIES = 3  # orders for one bet that can end without buying anything before giving up for the day
MOST_CONTRACTS = 500


@dataclass
class Bet:
    """What one strategy bought on one day, rebuilt from the orders. A both-ways bet has two."""

    strategy: str
    day: pd.Timestamp
    contract: str
    bought: int
    paid: float  # dollars, fees included
    sold: int
    received: float
    over: bool = False  # nothing left: sold, or expired worth nothing

    @property
    def left(self) -> int:
        return 0 if self.over else self.bought - self.sold

    @property
    def expiry(self) -> pd.Timestamp:
        return pd.Timestamp(Contract.parse(self.contract).expiry)


def rebuild_bets(orders: list[Order], today: pd.Timestamp) -> list[Bet]:
    bets: dict[tuple, Bet] = {}
    for o in orders:
        if o.group != GROUP or o.filled < 1:
            continue
        day = pd.Timestamp(o.key)
        bet = bets.setdefault(
            (o.strategy, day, o.symbol), Bet(o.strategy, day, o.symbol, 0, 0.0, 0, 0.0)
        )
        if o.side == "buy":
            bet.bought += o.filled
            bet.paid -= o.cash
        else:
            bet.sold += o.filled
            bet.received += o.cash
    for bet in bets.values():
        bet.over = bet.sold >= bet.bought or bet.expiry < today
    return list(bets.values())


# ---------- prices ----------


class Prices:
    """What the program needs from Alpaca's free data."""

    def __init__(self, data: AlpacaData, iv: pd.DataFrame, max_age_s: float = QUOTE_AGE_S):
        self.data = data
        self.iv = iv
        self.max_age_s = max_age_s
        self._tables = None

    def tables(self, now: datetime) -> dict[str, pd.DataFrame]:
        """Each stock's day table, today's row included. Kept once that row is there, since it's
        fixed after 10:00."""
        today = _new_york(now).normalize()
        if self._tables is None or self._tables[MARKET].index[-1] != today:
            got = self.data.bars(
                STOCK_BARS,
                list(SYMBOLS),
                timeframe="30Min",
                start=(now - timedelta(days=260)).date().isoformat(),
                end=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                feed="iex",
                adjustment="split",
            )
            half = {s: to_frame(got.get(s, [])) for s in SYMBOLS}
            self._tables = day_tables({s: t for s, t in half.items() if len(t)}, self.iv)
        return self._tables

    def stocks(self, now: datetime) -> dict[str, float]:
        """Each stock's price in the last few minutes."""
        got = self.data.bars(
            STOCK_BARS,
            list(SYMBOLS),
            timeframe="1Min",
            start=(now - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            end=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            feed="iex",
            adjustment="split",
        )
        return {s: float(rows[-1]["c"]) for s, rows in got.items() if rows}

    def volatility(self, symbol: str) -> float:
        known = self.iv[symbol].dropna() if symbol in self.iv else ()
        return float(known.iloc[-1]) if len(known) else 0.35

    def listed(self, symbol: str, first: pd.Timestamp) -> tuple[str, dict] | None:
        """(the first expiry from that day on, its strikes to buy), or None."""
        kinds: dict[str, dict[str, set]] = {}
        for page in self.data.pages(
            OPTION_CONTRACTS,
            underlying_symbols=symbol,
            status="active",
            expiration_date_gte=first.strftime("%Y-%m-%d"),
            expiration_date_lte=(first + pd.Timedelta(days=10)).strftime("%Y-%m-%d"),
            limit=10_000,
        ):
            for c in page.get("option_contracts") or []:
                if c["root_symbol"] == symbol and c.get("tradable", True):
                    sides = kinds.setdefault(c["expiration_date"], {"C": set(), "P": set()})
                    sides[c["type"][0].upper()].add(float(c["strike_price"]))
        if not kinds:
            return None
        expiry = min(kinds)
        return expiry, {k: sorted(v) for k, v in kinds[expiry].items()}

    def quotes(self, contracts: list[str], now: datetime) -> dict[str, tuple[float, float]]:
        """{contract: (price to sell at, price to buy at)}, leaving out missing or old ones."""
        if not contracts:
            return {}
        page = self.data.get(OPTION_QUOTES, symbols=",".join(contracts), feed="indicative")
        out = {}
        for name, q in (page.get("quotes") or {}).items():
            age = (pd.Timestamp(now) - pd.Timestamp(q["t"])).total_seconds()
            if age <= self.max_age_s and q["ap"] > 0:
                out[name] = (float(q["bp"]), float(q["ap"]))
        return out


# ---------- one look at the market ----------


@dataclass
class Player:
    """A strategy on the roster."""

    name: str
    code: str
    settings: Settings
    money: float  # what it started with
    since: str
    passed: bool


def load_roster(paths: Paths, strategies: Path = STRATEGIES) -> list[Player]:
    file = paths.runs / "roster.json"
    if not file.exists():
        return []
    out = []
    for row in json.loads(file.read_text("utf-8"))["strategies"]:
        code = (paths.root / strategies / f"{row['name']}.py").read_text("utf-8")
        out.append(
            Player(
                row["name"],
                code,
                read_settings(code),
                float(row["money"]),
                row["since"],
                bool(row["passed"]),
            )
        )
    return out


class Desk:
    def __init__(self, players, prices, broker, read, open_at, close_at, days):
        self.players = players
        self.prices = prices
        self.broker = broker
        self.read = read  # () -> every order of ours at the broker
        self.open_at = open_at  # today's opening and closing time, New York
        self.close_at = close_at
        self.days = days  # trading days up to a month ahead
        self.log: list[str] = []

    def look(self, now: datetime) -> None:
        """Sell what's due, renew the offers, and place today's bets. Safe to repeat."""
        clock = _new_york(now)
        today = clock.normalize()
        orders = self.read()
        bets = rebuild_bets(orders, today)
        for bet in [b for b in bets if b.left > 0]:
            player = next((p for p in self.players if p.name == bet.strategy), None)
            self._mind(bet, player.settings if player else None, bets, orders, now)
        if today + FIRST_ENTRY <= clock < min(today + LAST_ENTRY, self.close_at - CLOSING_GAP):
            for player in self.players:
                self._bet(player, now)

    def last_moment(self, bet: Bet, settings: Settings | None) -> pd.Timestamp:
        """When a bet is sold no matter what."""
        last = bet.expiry
        if settings and settings.hold_days is not None:
            later = [d for d in self.days if d >= bet.day]
            if len(later) > settings.hold_days:
                last = min(last, later[settings.hold_days])
        known = [d for d in self.days if d <= last]
        last = known[-1] if known else last
        today = self.close_at.normalize()
        ends = self.close_at if last == today else last + pd.Timedelta(hours=16)
        return ends - CLOSING_GAP

    def _mind(self, bet, settings, bets, orders, now) -> None:
        clock = _new_york(now)
        today = clock.normalize()
        mine = [
            o
            for o in orders
            if (o.group, o.strategy, o.key, o.symbol)
            == (GROUP, bet.strategy, f"{bet.day:%Y%m%d}", bet.contract)
            and o.side == "sell"
        ]
        # A strategy that left the roster sells at once.
        if settings is None or clock >= self.last_moment(bet, settings):
            return self._sell_now(bet, mine, now)
        if bet.expiry == today:
            self.broker.dont_exercise(bet.contract)
        if settings.sell_at is None:
            return
        pair = [b for b in bets if (b.strategy, b.day) == (bet.strategy, bet.day)]
        if len(pair) > 1:  # both ways: sell both once they're worth the target together
            quotes = self.prices.quotes([b.contract for b in pair if b.left > 0], now)
            worth = sum(quotes.get(b.contract, (0, 0))[0] * CONTRACT * b.left for b in pair)
            if worth >= settings.sell_at * sum(b.paid for b in pair):
                self._sell_now(bet, mine, now)
            return
        price = tick(settings.sell_at * bet.paid / bet.bought / CONTRACT)
        if any(not o.over for o in mine):
            return
        step = f"target{today:%Y%m%d}"
        if not any(o.step == step for o in mine) and self._send(
            bet.strategy, bet.day, step, bet.contract, "sell", bet.left, price
        ):
            return self._say(
                f"{bet.strategy}: offer to sell {bet.left} {bet.contract} at ${price:.2f}"
            )
        # No offer is waiting, such as when the broker refuses one so far away: watch the price.
        quote = self.prices.quotes([bet.contract], now).get(bet.contract)
        if quote and quote[0] >= price:
            self._sell_now(bet, mine, now)

    def _sell_now(self, bet, mine, now) -> None:
        """Sell at the going price. Each look tries again at the new price until it's gone."""
        waiting = [o for o in mine if not o.over]
        for o in waiting:
            self.broker.cancel(o)
        if waiting:
            return  # the next look sells, once the broker says the old offer is gone
        quote = self.prices.quotes([bet.contract], now).get(bet.contract)
        if quote is None or quote[0] < 0.01:
            if bet.expiry == _new_york(now).normalize():
                self.broker.dont_exercise(bet.contract)
            return self._say(f"{bet.strategy}: nobody wants {bet.contract} right now")
        kind = Contract.parse(bet.contract).kind
        number, _ = next_try(mine, f"sell{kind}")
        price = tick(quote[0], down=True)
        step = f"sell{kind}{number}"
        if self._send(bet.strategy, bet.day, step, bet.contract, "sell", bet.left, price):
            self._say(f"{bet.strategy}: selling {bet.left} {bet.contract} at ${price:.2f}")

    def _send(self, strategy, day, step, contract, side, qty, price) -> bool:
        name = name_of(GROUP, strategy, f"{day:%Y%m%d}", step)
        return self.broker.order(name, contract, side, qty, price, opening=side == "buy")

    def money(self, player: Player, bets: list[Bet]) -> tuple[float, float]:
        """(cash, cash plus what open bets cost) of one strategy."""
        mine = [b for b in bets if b.strategy == player.name]
        cash = player.money + sum(b.received - b.paid for b in mine)
        return cash, cash + sum(b.paid * b.left / b.bought for b in mine if b.left)

    def _bet(self, player: Player, now: datetime) -> None:
        today = _new_york(now).normalize()
        # Read the orders again: another strategy may have just bet.
        orders = self.read()
        sent = [
            o
            for o in orders
            if (o.group, o.strategy, o.key) == (GROUP, player.name, f"{today:%Y%m%d}")
            and o.side == "buy"
        ]
        for o in sent:
            if not o.over:
                self.broker.cancel(o)  # nobody sold to us within a minute
        if any(o.filled or not o.over for o in sent):
            return  # today's bet is made, or still being settled
        number = max((int(o.step[4:]) for o in sent), default=0) + 1
        if number > TRIES:
            return
        choice = self._choose(player, orders, now)
        if choice is None:
            return
        contracts, asks, qty = choice
        for contract, ask in zip(contracts, asks, strict=True):
            step = f"buy{Contract.parse(contract).kind}{number}"
            if self._send(player.name, today, step, contract, "buy", qty, ask):
                cost = qty * (ask * CONTRACT + FEE)
                self._say(
                    f"{player.name}: buying {qty} {contract} at up to ${ask:.2f}. The most this "
                    f"can lose is ${cost:,.0f}"
                )

    def _choose(self, player: Player, orders: list[Order], now):
        """(contracts, prices, how many of each) for today's bet, or None."""
        today = _new_york(now).normalize()
        tables = self.prices.tables(now)
        if tables[MARKET].index[-1] != today:
            return self._say("Today's prices aren't in yet")
        scores, failure = run_scores(player.code, tables)
        if failure:
            return self._say(f"{player.name}: its code failed: {failure.error[-200:]}")
        ranked = sorted(
            (-float(s.iloc[-1]), symbol)
            for symbol, s in scores.items()
            if s.index[-1] == today and s.iloc[-1] == s.iloc[-1]
        )
        if not ranked:
            return self._say(f"{player.name}: no stock fits its rule today")
        busy = busy_stocks(orders, today)
        stocks = self.prices.stocks(now)
        cash, worth = self.money(player, rebuild_bets(orders, today))
        settings = player.settings
        for _, symbol in ranked[:3]:
            if symbol in busy:
                self._say(f"{player.name}: {symbol} is already bet on, or lost in the last 30 days")
                continue
            found = self.prices.listed(symbol, today + pd.Timedelta(days=settings.days_to_expiry))
            if found is None or symbol not in stocks:
                self._say(f"{player.name}: no options to pick from for {symbol}")
                continue
            expiry, strikes = found
            picked = pick_contracts(
                structure_for(settings),
                symbol,
                stocks[symbol],
                self.prices.volatility(symbol),
                expiry,
                (pd.Timestamp(expiry) - today).days,
                strikes,
            )
            names = [c.symbol for c in picked or []]
            quotes = self.prices.quotes(names, now)
            if not names or len(quotes) < len(names):
                self._say(f"{player.name}: no fresh price for {symbol}'s options")
                continue
            asks = [tick(quotes[n][1]) for n in names]
            if min(asks) < MIN_PRICE or min(quotes[n][0] for n in names) <= 0:
                self._say(f"{player.name}: {symbol}'s options are too cheap to sell again")
                continue
            unit = sum(asks) + FEE / CONTRACT * (len(asks) - 1)
            qty = min(contracts_to_buy(min(worth * settings.share, cash), unit), MOST_CONTRACTS)
            if qty < 1:
                self._say(f"{player.name}: not enough money left for one {symbol} option")
                continue
            return names, asks, qty
        return None

    def _say(self, text: str) -> None:
        self.log.append(text)
        print(text, flush=True)


def status(desk: Desk, now: datetime) -> dict:
    """For the dashboard. Nothing secret in here."""
    today = _new_york(now).normalize()
    bets = rebuild_bets(desk.read(), today)
    quotes = desk.prices.quotes(sorted({b.contract for b in bets if b.left > 0}), now)
    rows = []
    for b in bets:
        price = quotes.get(b.contract, (None, None))[0]
        rows.append(
            {
                "strategy": b.strategy,
                "day": b.day.strftime("%Y-%m-%d"),
                "contract": b.contract,
                "qty": b.bought,
                "left": b.left,
                "paid": round(b.paid, 2),
                "received": round(b.received, 2),
                "value": None
                if b.left and price is None
                else round((price or 0.0) * CONTRACT * b.left, 2),
            }
        )
    return {
        "strategies": [
            {
                "name": p.name,
                "money": p.money,
                "cash": round(desk.money(p, bets)[0], 2),
                "passed": p.passed,
                "since": p.since,
            }
            for p in desk.players
        ],
        "bets": rows,
        "log": desk.log[-20:],
    }
