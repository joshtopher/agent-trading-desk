"""Place Big bets in the options PAPER account. Runs free on GitHub Actions.

uv run python -m trading.options.bigbets.live            # practice: decides, sends nothing
uv run python -m trading.options.bigbets.live --send     # sends orders to the paper account

Each strategy in runs/bigbets/roster.json makes at most one bet a day, picked with what was known
at 10:00 AM. Between 10:00 AM and 2 PM the first look that can place it, does. A bet waits at the
broker with an offer to sell at its target price, renewed each morning, and is sold at 2:45 PM on
its last day.

GitHub can start a run hours late, twice, or never, so nothing is remembered between runs. The
broker's own list of orders is the memory: every order carries a name made from the strategy, the
day and its purpose, and the broker refuses a second order with the same name.

It can only buy options and sell what it bought, so a bet can't lose more than it cost. The kill
switch (runs/KILL_SWITCH in the repo, or the repo variable TRADING_KILL_SWITCH=1) stops it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from trading.core import alpaca_paper
from trading.core.kill_switch import KILL_SWITCH_FILE, kill_switch_on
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
from trading.options.engine.backtest import FEE, WASH_DAYS
from trading.options.engine.market import MARKET, SYMBOLS, to_frame
from trading.options.live.feed import _new_york
from trading.options.live.github import GitHub, NoGitHub
from trading.options.structures import CONTRACT, Contract, pick_contracts

REPO = "joshtopher/agent-trading-desk"
STATUS_FILE = "bigbets.json"
PREFIX = "bigbet"
STRATEGIES = Path("trading/options/bigbets/strategies/trading")
LAST_ENTRY = pd.Timedelta(hours=14)
QUOTE_AGE_S = 120  # quiet options go a while without a new price
TRIES = 3  # orders for one bet that can end without buying anything before giving up for the day
MOST_CONTRACTS = 500
FILL_WAIT_S = 30
LOOK_EVERY_S = 60
WAIT_FOR_OPEN = timedelta(hours=5, minutes=20)  # GitHub ends a job after 6 hours
SHIFT = timedelta(minutes=45)  # then a new run takes over and reads the switches afresh
OVER = {"filled", "canceled", "expired", "rejected", "replaced", "done_for_day"}


# ---------- names and memory ----------


def order_name(strategy: str, day: pd.Timestamp, what: str) -> str:
    return f"{PREFIX}.{strategy}.{day:%Y%m%d}.{what}"


@dataclass
class Order:
    """One of our orders at the broker."""

    id: str
    strategy: str
    day: pd.Timestamp
    what: str  # buy1C, target20261228, sell1445...
    contract: str
    side: str
    qty: int
    filled: int
    price: float
    status: str
    at: str

    @property
    def over(self) -> bool:
        return self.status in OVER


def read_orders(client) -> list[Order]:
    """Every order this program ever sent, oldest first, from the broker."""
    from alpaca.common.enums import Sort
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest

    out, after = [], None
    while True:
        page = client.get_orders(
            GetOrdersRequest(
                status=QueryOrderStatus.ALL, limit=500, direction=Sort.ASC, after=after
            )
        )
        for o in page:
            parts = str(o.client_order_id or "").split(".")
            if len(parts) != 4 or parts[0] != PREFIX:
                continue
            out.append(
                Order(
                    str(o.id),
                    parts[1],
                    pd.Timestamp(parts[2]),
                    parts[3],
                    o.symbol,
                    _value(o.side),
                    int(float(o.qty or 0)),
                    int(float(o.filled_qty or 0)),
                    float(o.filled_avg_price or 0),
                    _value(o.status),
                    _new_york(o.submitted_at).strftime("%Y-%m-%d %H:%M"),
                )
            )
        if len(page) < 500:
            return out
        after = page[-1].submitted_at


def _value(x) -> str:
    return str(getattr(x, "value", x))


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
    def symbol(self) -> str:
        return Contract.parse(self.contract).stock

    @property
    def expiry(self) -> pd.Timestamp:
        return pd.Timestamp(Contract.parse(self.contract).expiry)


def rebuild_bets(orders: list[Order], today: pd.Timestamp) -> list[Bet]:
    bets: dict[tuple, Bet] = {}
    for o in orders:
        key = (o.strategy, o.day, o.contract)
        if o.filled < 1:
            continue
        bet = bets.setdefault(key, Bet(o.strategy, o.day, o.contract, 0, 0.0, 0, 0.0))
        if o.side == "buy":
            bet.bought += o.filled
            bet.paid += o.filled * (o.price * CONTRACT + FEE)
        else:
            bet.sold += o.filled
            bet.received += o.filled * (o.price * CONTRACT - FEE)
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
        """Each stock's day table, today's row included. Read once: it's fixed after 10:00."""
        if self._tables is None:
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


# ---------- the broker ----------


class Broker:
    """Sends to the options paper account. In practice mode it only says what it would send."""

    def __init__(self, client, *, send: bool, sleep=time.sleep):
        self.client = client
        self.send = send
        self._sleep = sleep

    def order(self, name: str, contract: str, side: str, qty: int, price: float) -> bool:
        """One limit order, good for today. False if the broker already has one by this name, or
        refuses it."""
        from alpaca.trading.enums import PositionIntent, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest

        if not self.send:
            return True
        intent = PositionIntent.BUY_TO_OPEN if side == "buy" else PositionIntent.SELL_TO_CLOSE
        request = LimitOrderRequest(
            symbol=contract,
            qty=qty,
            side=side,
            position_intent=intent,
            time_in_force=TimeInForce.DAY,
            limit_price=price,
            client_order_id=name,
        )
        try:
            self.client.submit_order(request)
        except Exception as exc:
            print(f"The broker refused {name}: {str(exc)[:200]}")
            return False
        return True

    def cancel(self, order: Order) -> None:
        if not self.send:
            return
        try:
            self.client.cancel_order_by_id(order.id)
        except Exception as exc:
            print(f"Couldn't cancel {order.strategy} {order.what}: {str(exc)[:120]}")

    def dont_exercise(self, contract: str) -> None:
        """Tell the broker not to turn this option into shares when it ends. Shares could lose
        more than the bet cost."""
        if not self.send:
            return
        try:
            self.client.post(f"/positions/{contract}/do-not-exercise")
        except Exception as exc:
            print(f"Couldn't set {contract} to not be exercised: {str(exc)[:120]}")

    def wait(self, seconds: float) -> None:
        if self.send:
            self._sleep(seconds)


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
        if today + ENTRY <= clock < min(today + LAST_ENTRY, self.close_at - CLOSING_GAP):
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
            if (o.strategy, o.day, o.contract) == (bet.strategy, bet.day, bet.contract)
            and o.side == "sell"
        ]
        waiting = [o for o in mine if not o.over]
        # A strategy that left the roster sells at once.
        if settings is None or clock >= self.last_moment(bet, settings):
            return self._sell_now(bet, mine, waiting, now)
        if bet.expiry == today:
            self.broker.dont_exercise(bet.contract)
        if settings.sell_at is None:
            return
        pair = [b for b in bets if (b.strategy, b.day) == (bet.strategy, bet.day)]
        if len(pair) > 1:  # both ways: sell both once they're worth the target together
            quotes = self.prices.quotes([b.contract for b in pair if b.left > 0], now)
            worth = sum(quotes.get(b.contract, (0, 0))[0] * CONTRACT * b.left for b in pair)
            if worth >= settings.sell_at * sum(b.paid for b in pair):
                self._sell_now(bet, mine, waiting, now)
            return
        name = order_name(bet.strategy, bet.day, f"target{today:%Y%m%d}")
        if waiting or any(o.what == f"target{today:%Y%m%d}" for o in mine):
            return
        price = tick(settings.sell_at * bet.paid / bet.bought / CONTRACT)
        if self.broker.order(name, bet.contract, "sell", bet.left, price):
            self._say(f"{bet.strategy}: offer to sell {bet.left} {bet.contract} at ${price:.2f}")

    def _sell_now(self, bet, mine, waiting, now) -> None:
        """Sell at the going price. Each look tries again at the new price until it's gone."""
        clock = _new_york(now)
        if waiting:
            for o in waiting:
                self.broker.cancel(o)
            return  # the next look sells, once the broker says the old offer is gone
        quote = self.prices.quotes([bet.contract], now).get(bet.contract)
        if quote is None or quote[0] < 0.01:
            if bet.expiry == clock.normalize():
                self.broker.dont_exercise(bet.contract)
            return self._say(f"{bet.strategy}: nobody wants {bet.contract} right now")
        name = order_name(bet.strategy, bet.day, f"sell{clock:%m%d%H%M}")
        if self.broker.order(name, bet.contract, "sell", bet.left, tick(quote[0], down=True)):
            self._say(f"{bet.strategy}: selling {bet.left} {bet.contract} at ${quote[0]:.2f}")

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
            if o.strategy == player.name and o.day == today and o.what.startswith("buy")
        ]
        if any(o.filled or not o.over for o in sent):
            return  # today's bet is made, or waiting to fill
        tries = max((int(o.what[3]) for o in sent), default=0)
        if tries >= TRIES:
            return
        bets = rebuild_bets(orders, today)
        choice = self._choose(player, bets, now)
        if choice is None:
            return
        contracts, asks, qty = choice
        for contract, ask in zip(contracts, asks, strict=True):
            name = order_name(player.name, today, f"buy{tries + 1}{Contract.parse(contract).kind}")
            if self.broker.order(name, contract, "buy", qty, ask):
                cost = qty * (ask * CONTRACT + FEE)
                self._say(
                    f"{player.name}: buying {qty} {contract} at up to ${ask:.2f}. The most this "
                    f"can lose is ${cost:,.0f}"
                )
        self.broker.wait(FILL_WAIT_S)
        for o in self.read():
            if o.strategy == player.name and o.day == today and o.side == "buy" and not o.over:
                self.broker.cancel(o)

    def _choose(self, player: Player, bets: list[Bet], now):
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
        resting = {
            b.symbol
            for b in bets
            if b.left > 0 or (b.received < b.paid and today < _ended(b, today) + WASH_DAYS)
        }
        stocks = self.prices.stocks(now)
        cash, worth = self.money(player, bets)
        settings = player.settings
        for _, symbol in ranked[:3]:
            if symbol in resting:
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


def _ended(bet: Bet, today: pd.Timestamp) -> pd.Timestamp:
    """The latest a finished bet can have ended: the wash sale rule counts from there."""
    return min(bet.expiry, today)


def tick(price: float, *, down: bool = False) -> float:
    """A price the exchange accepts: whole cents under $3, else steps of 5 cents."""
    step = 1 if price < 3 else 5
    cents = price * 100 / step
    cents = int(cents + 1e-6) if down else -int(-(cents - 1e-6) // 1)
    return round(max(cents, 1) * step / 100, 2)


def status(desk: Desk, now: datetime, *, mode: str) -> dict:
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
        "updated": now.isoformat(timespec="seconds"),
        "mode": mode,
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


# ---------- running ----------


def stopped(github) -> bool:
    """The kill switch, read afresh: this run may be older than the switch."""
    if kill_switch_on():
        return True
    if isinstance(github, NoGitHub):
        return False
    try:
        github._call("GET", f"contents/{KILL_SWITCH_FILE}")
        return True
    except urllib.error.HTTPError as err:
        if err.code != 404:
            print(f"Couldn't check the kill switch ({err.code}), so nothing is sent this minute.")
        return err.code != 404
    except OSError:
        print("Couldn't check the kill switch, so nothing is sent this minute.")
        return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--send", action="store_true", help="send orders to the paper account")
    parser.add_argument("--pretend", default="", help="practice as if it were this moment (UTC)")
    args = parser.parse_args(argv)
    if args.pretend and args.send:
        parser.error("--pretend never sends orders")

    paths = Paths(desk="bigbets")
    players = load_roster(paths)
    print(f"Big bets: {', '.join(p.name for p in players) or 'no strategy yet'}")
    if not players:
        return 0
    client = alpaca_paper.paper_client("options")
    began = datetime.now(UTC)
    now = datetime.fromisoformat(args.pretend) if args.pretend else began
    today = _new_york(now).normalize()
    calendar = _calendar(client, today)
    day = next((d for d in calendar if pd.Timestamp(d.date) == today), None)
    if day is None:
        print("The market is closed today.")
        return 0
    open_at, close_at = pd.Timestamp(day.open), pd.Timestamp(day.close)
    iv = pd.read_csv(Path("runs/options/iv.csv"), index_col="date", parse_dates=True)
    data = AlpacaData(*alpaca_paper.require_keys("options"))
    desk = Desk(
        players,
        Prices(data, iv[iv.index < today], float("inf") if args.pretend else QUOTE_AGE_S),
        Broker(client, send=args.send),
        lambda: read_orders(client),
        open_at,
        close_at,
        [pd.Timestamp(d.date) for d in calendar],
    )
    token = os.getenv("TRADER_GITHUB_TOKEN")
    github = GitHub(os.getenv("GITHUB_REPOSITORY", REPO), token) if token else NoGitHub()
    github.file = STATUS_FILE
    if args.pretend:
        desk.look(now)
        print(json.dumps(status(desk, now, mode="practice"), indent=1))
        return 0
    return _shift(desk, github, client, began, open_at, close_at, send=args.send)


def _shift(desk, github, client, began, open_at, close_at, *, send) -> int:
    """Look once a minute until this run's time is up. Returns 0, and writes "again" for the
    workflow when another run should take over."""
    now = datetime.now(UTC)
    wait = open_at - _new_york(now)
    if wait > WAIT_FOR_OPEN:
        print("Too early: a later run will catch the open.")
        return 0
    if wait > pd.Timedelta(0):
        print(f"Waiting for the open at {open_at:%H:%M}.", flush=True)
        time.sleep(wait.total_seconds())
    until = datetime.now(UTC) + SHIFT
    saved, failures = 0.0, 0
    while True:
        now = datetime.now(UTC)
        if _new_york(now) >= close_at:
            print("The market closed.")
            break
        if now >= until:
            _again()
            break
        try:
            halted = stopped(github)
            if halted:
                for o in read_orders(client):
                    if not o.over:
                        desk.broker.cancel(o)
            else:
                desk.look(now)
            failures = 0
            if time.time() - saved > 600:
                mode = "stopped" if halted else ("paper" if send else "practice")
                _save(github, status(desk, now, mode=mode))
                saved = time.time()
        except Exception as exc:  # one bad minute shouldn't end the day
            failures += 1
            print(f"{_new_york(now):%H:%M} problem: {type(exc).__name__}: {str(exc)[:200]}")
            if failures >= 15:
                raise
        time.sleep(LOOK_EVERY_S)
    _save(github, status(desk, datetime.now(UTC), mode="paper" if send else "practice"))
    return 0


def _again() -> None:
    print("Handing over to a new run.")
    out = os.getenv("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write("again=true\n")


def _save(github, body: dict) -> None:
    try:
        github.save_status(body)
    except Exception as exc:
        print(f"Couldn't save the status: {type(exc).__name__}")


def _calendar(client, today):
    from alpaca.trading.requests import GetCalendarRequest

    return client.get_calendar(
        GetCalendarRequest(
            start=(today - pd.Timedelta(days=60)).date(), end=(today + pd.Timedelta(days=45)).date()
        )
    )


if __name__ == "__main__":
    sys.exit(main())
