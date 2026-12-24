"""Trade in the options PAPER account for free, on GitHub Actions (options-paper.yml).

uv run python -m trading.options.live.free_run            # practice: decides, sends nothing
uv run python -m trading.options.live.free_run --send     # sends orders to the paper account

Once a minute it looks at the market for two groups: Big bets (trading/options/bigbets/live.py)
and strategies on trial (trial.py). GitHub can start it hours late, twice or never, so it keeps
no notes of its own: see orders.py.

The kill switch stops it: the file runs/KILL_SWITCH in the repo, or the repo variable
TRADING_KILL_SWITCH=1. It then takes back every waiting order and sends nothing. Options it
already holds stay as they are.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
from datetime import UTC, datetime, timedelta

import pandas as pd

from trading.core import alpaca_paper
from trading.core.kill_switch import KILL_SWITCH_FILE, kill_switch_on
from trading.core.paths import Paths
from trading.options.bigbets import live as bigbets
from trading.options.engine.alpaca_data import AlpacaData
from trading.options.live import trial
from trading.options.live.feed import Feed, _new_york
from trading.options.live.github import GitHub, NoGitHub
from trading.options.live.orders import Broker, read_orders

REPO = "joshtopher/agent-trading-desk"
LOOK_EVERY_S = 60
SAVE_EVERY_S = 600
WAIT_FOR_OPEN = timedelta(hours=5, minutes=20)  # GitHub ends a job after 6 hours
SHIFT = timedelta(minutes=45)  # then a new run takes over and reads the switches afresh
RETRY_S = 300
GIVE_UP_AFTER = 15  # bad minutes in a row, so the run fails and GitHub tells Josh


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


class Run:
    def __init__(self, client, *, send: bool, now: datetime, any_quote: bool = False):
        self.client = client
        self.send = send
        self.now = now
        today = _new_york(now).normalize()
        calendar = _calendar(client, today)
        self.days = [pd.Timestamp(d.date) for d in calendar]
        self.closes = [pd.Timestamp(d.close) for d in calendar]
        day = next((d for d in calendar if pd.Timestamp(d.date) == today), None)
        self.open_at = pd.Timestamp(day.open) if day else None
        self.close_at = pd.Timestamp(day.close) if day else None
        self.any_quote = any_quote
        self.desks: dict = {}

    def set_up(self, paths: Paths, bets_paths: Paths) -> None:
        """Load both groups. One that can't load doesn't stop the other."""
        now, client = self.now, self.client
        today = _new_york(now).normalize()
        iv = pd.read_csv(paths.runs / "iv.csv", index_col="date", parse_dates=True)
        iv = iv[iv.index < today]
        data = AlpacaData(*alpaca_paper.require_keys("options"))
        broker = Broker(client, send=self.send)

        def read():
            return read_orders(client)

        def shares():
            return {p.symbol: int(float(p.qty)) for p in client.get_all_positions()}

        age = float("inf") if self.any_quote else bigbets.QUOTE_AGE_S
        players = bigbets.load_roster(bets_paths)
        if players:
            self.desks["bigbets"] = bigbets.Desk(
                players,
                bigbets.Prices(data, iv, age),
                broker,
                read,
                self.open_at,
                self.close_at,
                self.days,
            )
        trials = trial.load_trials(paths)
        if trials:
            feed = Feed(data, iv)
            if self.any_quote:
                feed.max_quote_age = float("inf")
            minutes = int((self.close_at - self.open_at).total_seconds() // 60)
            feed.start_day(now, minutes)
            self.desks["trials"] = trial.TrialDesk(trials, feed, broker, read, shares, self.closes)

    def look(self, now: datetime) -> list[str]:
        """One look for each group. Returns what went wrong, if anything."""
        problems = []
        for name, desk in self.desks.items():
            try:
                if name == "trials" and not self.any_quote and not desk.feed.refresh(now):
                    problems.append("trials: the newest prices are missing")
                    continue
                desk.look(now)
            except Exception as exc:  # one group's bad minute shouldn't stop the other
                problems.append(f"{name}: {type(exc).__name__}: {str(exc)[:200]}")
        for p in problems:
            print(f"{_new_york(now):%H:%M} {p}", flush=True)
        return problems

    def take_back(self) -> None:
        broker = Broker(self.client, send=self.send)
        for o in read_orders(self.client):
            if not o.over:
                broker.cancel(o)

    def status(self, now: datetime, mode: str) -> dict:
        """For the dashboard. Nothing secret in here."""
        out = {
            "updated": now.isoformat(timespec="seconds"),
            "mode": mode,
            "strategies": [],
            "positions": [],
        }
        if "trials" in self.desks:
            out |= self.desks["trials"].status(now)
        if "bigbets" in self.desks:
            out["bigbets"] = bigbets.status(self.desks["bigbets"], now)
        return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--send", action="store_true", help="send orders to the paper account")
    parser.add_argument("--pretend", default="", help="practice as if it were this moment (UTC)")
    args = parser.parse_args(argv)
    if args.pretend and args.send:
        parser.error("--pretend never sends orders")
    now = datetime.fromisoformat(args.pretend) if args.pretend else datetime.now(UTC)
    client = alpaca_paper.paper_client("options")
    run = Run(client, send=args.send, now=now, any_quote=bool(args.pretend))
    if run.open_at is None:
        print("The market is closed today.")
        return 0
    paths, bets_paths = Paths(desk="options"), Paths(desk="bigbets")
    if args.pretend:
        run.set_up(paths, bets_paths)
        problems = run.look(now)
        print(json.dumps(run.status(now, "practice"), indent=1))
        return 1 if problems else 0
    token = os.getenv("TRADER_GITHUB_TOKEN")
    github = GitHub(os.getenv("GITHUB_REPOSITORY", REPO), token) if token else NoGitHub()
    return shift(run, github, paths, bets_paths)


def shift(run: Run, github, paths: Paths, bets_paths: Paths) -> int:
    """Look once a minute until this run's time is up, then hand over to a new run."""
    wait = run.open_at - _new_york(datetime.now(UTC))
    if _new_york(datetime.now(UTC)) >= run.close_at:
        print("The market already closed.")
        return 0
    if wait > WAIT_FOR_OPEN:
        print("Too early: a later run will catch the open.")
        return 0
    if wait > pd.Timedelta(0):
        print(f"Waiting for the open at {run.open_at:%H:%M}.", flush=True)
        time.sleep(wait.total_seconds() + 60)
    run.now = datetime.now(UTC)
    try:
        run.set_up(paths, bets_paths)
    except Exception as exc:  # the broker or its prices are down: try again with a new run
        print(f"Couldn't start: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
        time.sleep(RETRY_S)
        hand_over()
        return 1
    print(f"Groups: {', '.join(run.desks) or 'none'}. Sending orders: {run.send}", flush=True)
    if not run.desks:
        return 0
    until = datetime.now(UTC) + SHIFT
    saved, bad = 0.0, 0
    mode = "paper" if run.send else "practice"
    while True:
        now = datetime.now(UTC)
        if _new_york(now) >= run.close_at:
            print("The market closed.")
            break
        if now >= until:
            hand_over()
            break
        try:
            if stopped(github):
                mode = "stopped"
                run.take_back()
                problems = []
            else:
                mode = "paper" if run.send else "practice"
                problems = run.look(now)
        except Exception as exc:
            problems = [f"{type(exc).__name__}: {str(exc)[:200]}"]
            print(f"{_new_york(now):%H:%M} {problems[0]}", flush=True)
        bad = bad + 1 if problems else 0
        if bad >= GIVE_UP_AFTER:
            hand_over()
            print("Too many bad minutes in a row.")
            return 1
        if time.time() - saved > SAVE_EVERY_S:
            save(run, github, mode)
            saved = time.time()
        time.sleep(LOOK_EVERY_S)
    save(run, github, mode)
    return 0


def hand_over() -> None:
    """Tell the workflow to start the next run."""
    print("Handing over to a new run.")
    out = os.getenv("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write("again=true\n")


def save(run: Run, github, mode: str) -> None:
    try:
        github.save_status(run.status(datetime.now(UTC), mode))
    except Exception as exc:
        print(f"Couldn't save the status: {type(exc).__name__}: {str(exc)[:200]}")


def _calendar(client, today):
    from alpaca.trading.requests import GetCalendarRequest

    return client.get_calendar(
        GetCalendarRequest(
            start=(today - pd.Timedelta(days=60)).date(), end=(today + pd.Timedelta(days=45)).date()
        )
    )


if __name__ == "__main__":
    sys.exit(main())
