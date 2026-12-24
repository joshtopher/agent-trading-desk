"""The options desk's trading program. Runs on a small server through market hours.

uv run python -m trading.options.live.fast_loop            # practice: decides, sends nothing
uv run python -m trading.options.live.fast_loop --send     # sends orders to the paper account

Every minute from 9:30 AM to 4 PM New York time it:
1. gets the newest prices of the 21 stocks,
2. runs each strategy on the roster, in the sandbox,
3. opens a position where a strategy's signal just turned on, and closes where it turned off or
   the option expires today.

Two switches, both repo variables on GitHub, are read every minute:
- OPTIONS_ORDERS must be "on" for --send to send anything. Otherwise it practices.
- TRADING_KILL_SWITCH set to 1 stops every new order at once, for both desks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from trading.core import alpaca_paper
from trading.core.kill_switch import kill_switch_on
from trading.core.paths import Paths, append_jsonl
from trading.options.engine.alpaca_data import AlpacaData
from trading.options.engine.backtest import LAST_HOUR, how_many
from trading.options.engine.evaluate import pack, run_tables
from trading.options.live.book import Book, Position, unit_cost
from trading.options.live.broker import NotFilled, PaperBroker, PracticeBroker
from trading.options.live.feed import Feed, _new_york
from trading.options.live.github import GitHub, NoGitHub
from trading.options.strategies.interface import read_settings
from trading.options.structures import STRUCTURES, Contract, money_needed, pick_contracts

REPO = "joshtopher/agent-trading-desk"
STATUS_EVERY_S = 300
STRATEGY_TIMEOUT_S = 20
STATE = Path("data/options/live")


class Trader:
    """Decides and trades for one minute at a time. Everything it talks to is passed in, so
    tests can run it with made-up prices."""

    def __init__(self, feed, broker, book: Book, strategies: dict[str, str], money: dict):
        self.feed = feed
        self.broker = broker
        self.book = book
        self.strategies = strategies  # name -> code
        self.settings = {name: read_settings(code) for name, code in strategies.items()}
        self.money = money  # name -> dollars
        self.last_minute: pd.Timestamp | None = None
        self.log: list[dict] = []

    def step(self, now: datetime, *, allowed: bool = True) -> list[dict]:
        """One minute. `allowed` False (kill switch) means look, but don't trade."""
        self.log = []
        tables = self.feed.tables()
        minute = next(iter(tables.values())).index[-1]
        since = self.last_minute or minute - pd.Timedelta(minutes=1)
        self.last_minute = minute
        if not allowed:
            return self.log
        packed = {s: pack(t) for s, t in tables.items()}
        for name, code in self.strategies.items():
            raw, failure = run_tables(code, packed, STRATEGY_TIMEOUT_S)
            if failure:
                self._note(now, name, "", "error", detail=failure.error)
                continue
            for symbol, table in tables.items():
                signal = pd.Series(raw[symbol], index=table.index)
                self._follow(now, name, symbol, signal, since, float(table["close"].iloc[-1]))
        # Positions of strategies that left the roster are closed too.
        for p in list(self.book.positions):
            if p.strategy not in self.strategies:
                self._close(now, p, float(tables[p.symbol]["close"].iloc[-1]), "left the roster")
        self.book.save()
        return self.log

    def _follow(self, now, name, symbol, signal: pd.Series, since, stock: float) -> None:
        wants = signal.iloc[-1] == 1.0
        held = self.book.held(name, symbol)
        clock = _new_york(now)
        if held:
            expired = clock >= pd.Timestamp(held.expiry) + LAST_HOUR
            if expired or not wants:
                self._close(now, held, stock, "last day" if expired else "signal turned off")
            return
        before = signal.shift(1, fill_value=0.0)
        just_on = bool(((signal == 1.0) & (before == 0.0) & (signal.index > since)).any())
        if wants and just_on:
            self._open(now, name, symbol, stock)

    def _open(self, now, name, symbol, stock: float) -> None:
        structure, days_out = self.settings[name]
        clock = _new_york(now)
        today = clock.strftime("%Y-%m-%d")
        if self.book.is_blocked(symbol, today):
            return self._note(now, name, symbol, "skipped", detail="wash sale rule")
        first = (clock.normalize() + pd.Timedelta(days=days_out)).strftime("%Y-%m-%d")
        listed = self.feed.expiries(symbol)
        expiry = next((e for e in sorted(listed) if e >= first), None)
        if expiry is None:
            return self._note(now, name, symbol, "skipped", detail="no expiry listed")
        s = STRUCTURES[structure]
        contracts = pick_contracts(
            s,
            symbol,
            stock,
            self._volatility(symbol),
            expiry,
            (pd.Timestamp(expiry) - clock.normalize()).days,
            dict.fromkeys("CP", listed[expiry]),
        )
        if contracts is None:
            return self._note(now, name, symbol, "skipped", detail="strikes too far apart")
        quotes = self.feed.quotes([c.symbol for c in contracts], now)
        if len(quotes) < len(contracts):
            return self._note(now, name, symbol, "skipped", detail="no fresh option price")
        # Buy at the asking price, sell at the bid.
        prices = [
            quotes[c.symbol][1 if leg.side > 0 else 0]
            for leg, c in zip(s.legs, contracts, strict=True)
        ]
        needed = money_needed(s, contracts, prices, stock)
        money = self.money.get(name, 0.0)
        qty = how_many(needed, money, self.book.free_cash(name, money))
        if qty < 1:
            return self._note(now, name, symbol, "skipped", detail="not enough cash")
        try:
            done = self.broker.open(structure, contracts, qty, prices, stock)
        except NotFilled as exc:
            return self._note(now, name, symbol, "not filled", detail=str(exc))
        paid = unit_cost(structure, done.prices, done.stock)
        self.book.positions.append(
            Position(
                name,
                symbol,
                structure,
                [c.symbol for c in contracts],
                done.qty,
                clock.strftime("%Y-%m-%d %H:%M"),
                round(paid, 2),
                round(money_needed(s, contracts, done.prices, done.stock), 2),
                round(paid, 2),
            )
        )
        self.book.save()
        self._note(
            now, name, symbol, "opened", kind=structure, qty=done.qty, cash=-round(paid, 2),
            contracts=[c.symbol for c in contracts],
        )  # fmt: skip

    def _close(self, now, p: Position, stock: float, why: str) -> None:
        contracts = [Contract.parse(c) for c in p.contracts]
        prices = self._closing_prices(p, now)
        if prices is None:
            return self._note(now, p.strategy, p.symbol, "waiting", detail="no fresh option price")
        try:
            done = self.broker.close(p.structure, contracts, p.qty, prices, stock)
        except NotFilled as exc:
            return self._note(now, p.strategy, p.symbol, "not filled", detail=str(exc))
        received = unit_cost(p.structure, done.prices, done.stock)
        left = p.qty - done.qty
        p.qty = done.qty
        profit = self.book.close(p, received, now)
        if left > 0:
            self.book.positions.append(Position(**{**p.__dict__, "qty": left}))
        self.book.save()
        self._note(
            now, p.strategy, p.symbol, "closed", kind=p.structure, qty=done.qty,
            cash=round(received, 2), profit=round(profit, 2), detail=why,
        )  # fmt: skip

    def _closing_prices(self, p: Position, now) -> list[float] | None:
        quotes = self.feed.quotes(p.contracts, now)
        if len(quotes) < len(p.contracts):
            return None
        return [
            quotes[c][0 if leg.side > 0 else 1]
            for leg, c in zip(STRUCTURES[p.structure].legs, p.contracts, strict=True)
        ]

    def update_values(self, now) -> None:
        """What each open position would bring in if closed now."""
        tables = None
        quotes = self.feed.quotes(
            sorted({c for p in self.book.positions for c in p.contracts}), now
        )
        for p in self.book.positions:
            legs = STRUCTURES[p.structure].legs
            if any(c not in quotes for c in p.contracts):
                continue
            prices = [
                quotes[c][0 if leg.side > 0 else 1]
                for leg, c in zip(legs, p.contracts, strict=True)
            ]
            tables = tables or self.feed.tables()
            stock = float(tables[p.symbol]["close"].iloc[-1])
            p.value = round(unit_cost(p.structure, prices, stock), 2)

    def _volatility(self, symbol: str) -> float:
        known = self.feed.iv[symbol].dropna() if symbol in self.feed.iv else ()
        return float(known.iloc[-1]) if len(known) else 0.35

    def _note(self, now, strategy, symbol, what, **more) -> None:
        self.log.append(
            {"ts": now.isoformat(timespec="seconds"), "strategy": strategy, "symbol": symbol,
             "what": what, "practice": not self.broker.sends, **more}
        )  # fmt: skip

    def status(self, now: datetime, *, stopped: bool) -> dict:
        """For the dashboard. Nothing secret in here."""
        today = _new_york(now).normalize()
        return {
            "updated": now.isoformat(timespec="seconds"),
            "mode": "stopped" if stopped else ("paper" if self.broker.sends else "practice"),
            "strategies": [
                {
                    "name": name,
                    "money": round(self.money.get(name, 0.0), 2),
                    "closed_profit": round(self.book.realized.get(name, 0.0), 2),
                    "open_profit": round(
                        sum(p.profit for p in self.book.positions if p.strategy == name), 2
                    ),
                }
                for name in self.strategies
            ],
            "positions": [
                {
                    "strategy": p.strategy,
                    "symbol": p.symbol,
                    "kind": p.structure,
                    "contracts": p.contracts,
                    "qty": p.qty,
                    "opened": p.opened,
                    "expiry": p.expiry,
                    "days_left": (pd.Timestamp(p.expiry) - today).days,
                    "paid": round(p.paid * p.qty, 2),
                    "value": round(p.value * p.qty, 2),
                    "profit": round(p.profit, 2),
                }
                for p in self.book.positions
            ],
        }


def load_roster(paths: Paths) -> tuple[dict[str, str], dict[str, float]]:
    """(code, dollars) of every strategy on the roster, from the newest daily run."""
    codes = {f.stem: f.read_text("utf-8") for f in sorted(paths.approved.glob("*.py"))}
    sleeves = {}
    if paths.sleeves.exists():
        sleeves = json.loads(paths.sleeves.read_text("utf-8"))["sleeves"]
    return codes, {name: float(sleeves.get(name, {}).get("dollars", 0.0)) for name in codes}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--send", action="store_true", help="send orders to the paper account")
    args = parser.parse_args(argv)

    paths = Paths(desk="options")
    client = alpaca_paper.paper_client("options")
    clock = client.get_clock()
    now = datetime.now(UTC)
    today = _new_york(now).date()
    [day] = client.get_calendar(_calendar_request(today)) or [None]
    if day is None or day.date != today:
        print("The market is closed today.")
        return 0

    data = AlpacaData(*alpaca_paper.require_keys("options"))
    iv_file = paths.runs / "iv.csv"
    iv = (
        pd.read_csv(iv_file, index_col="date", parse_dates=True)
        if iv_file.exists()
        else pd.DataFrame()
    )
    strategies, money = load_roster(paths)
    print(f"{len(strategies)} strategies on the roster: {', '.join(strategies) or 'none yet'}")
    token = os.getenv("TRADER_GITHUB_TOKEN")
    github = GitHub(os.getenv("TRADER_REPO", REPO), token) if token else NoGitHub()

    feed = Feed(data, iv)
    feed.start_day(now, int((day.close - day.open).total_seconds() // 60))
    practice, paper = PracticeBroker(), PaperBroker(client)
    traders = {
        False: Trader(feed, practice, Book.load(STATE / "practice.json"), strategies, money),
        True: Trader(feed, paper, Book.load(STATE / "paper.json"), strategies, money),
    }
    last_status = 0.0
    while True:
        now = datetime.now(UTC)
        clock = _new_york(now)
        if clock >= pd.Timestamp(day.close):
            print("The market closed.")
            return 0
        if clock < pd.Timestamp(day.open) + pd.Timedelta(minutes=1):
            time.sleep(5)
            continue
        stopped = kill_switch_on() or github.switch("TRADING_KILL_SWITCH") == "1"
        sending = args.send and github.switch("OPTIONS_ORDERS") == "on"
        trader = traders[sending]
        try:
            fresh = feed.refresh(now)
            for entry in trader.step(datetime.now(UTC), allowed=fresh and not stopped):
                print(json.dumps(entry))
                append_jsonl(STATE / "log.jsonl", entry)
            if time.time() - last_status >= STATUS_EVERY_S:
                trader.update_values(datetime.now(UTC))
                github.save_status(trader.status(datetime.now(UTC), stopped=stopped))
                last_status = time.time()
        except Exception as exc:  # one bad minute shouldn't end the day
            print(f"{clock:%H:%M} problem: {type(exc).__name__}: {str(exc)[:200]}")
        time.sleep(max(60 - time.time() % 60 + 2, 1))  # 2 seconds into the next minute


def _calendar_request(day):
    from alpaca.trading.requests import GetCalendarRequest

    return GetCalendarRequest(start=day, end=day)


if __name__ == "__main__":
    sys.exit(main())
