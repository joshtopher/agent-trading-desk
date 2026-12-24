"""Real option prices, looked up when a backtest needs them and kept in a small database.

Two kinds of question, each asked for many contracts at once:
- fills: what did this contract trade at in the minutes after we wanted it?
- closes: what was its last price each day?
A "no trade" answer is kept too, so nothing is asked twice.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from trading.options.engine.alpaca_data import OPTION_BARS

FILL_WINDOW_MIN = 15  # how long an order waits for a trade before the backtest gives up
CONTRACTS_PER_CALL = 100
WORKERS = 6

Fill = tuple[float, float, float]  # high, low, close of the minute it traded


class Quotes:
    def __init__(self, client, path: Path | str = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.client = client
        self._db = sqlite3.connect(str(path))
        self._db.executescript(
            "create table if not exists fills (contract text, minute text, high real, low real, "
            "close real, primary key (contract, minute)) without rowid;"
            "create table if not exists closes (contract text, day text, close real, "
            "primary key (contract, day)) without rowid;"
            "create table if not exists asked (contract text primary key, first text, last text) "
            "without rowid;"
        )

    def fills(self, wanted: Iterable[tuple[str, pd.Timestamp]]) -> dict:
        """{(contract, minute): (high, low, close) or None} for the first minute with a trade,
        from the asked minute to FILL_WINDOW_MIN later the same day."""
        wanted = set(wanted)
        out, missing = {}, {}
        for contract, minute in wanted:
            row = self._db.execute(
                "select high, low, close from fills where contract = ? and minute = ?",
                (contract, minute.isoformat()),
            ).fetchone()
            if row is None:
                missing.setdefault(minute.normalize(), []).append((contract, minute))
            else:
                out[contract, minute] = None if row[0] is None else row
        if missing and self.client is None:
            raise RuntimeError(
                "some option prices aren't saved, and there's no way to look them up"
            )
        with ThreadPoolExecutor(WORKERS) as pool:
            for found in pool.map(self._day_of_fills, missing.items()):
                self._db.executemany(
                    "insert or replace into fills values (?, ?, ?, ?, ?)",
                    [
                        (c, m.isoformat(), *(fill or (None, None, None)))
                        for (c, m), fill in found.items()
                    ],
                )
                self._db.commit()
                out |= found
        return out

    def _day_of_fills(self, item) -> dict:
        day, asks = item
        contracts = sorted({c for c, _ in asks})
        first, last = min(m for _, m in asks), max(m for _, m in asks)
        window = {
            "timeframe": "1Min",
            "start": _utc(first),
            "end": _utc(last + pd.Timedelta(minutes=FILL_WINDOW_MIN)),
        }
        bars = {}
        for i in range(0, len(contracts), CONTRACTS_PER_CALL):
            bars |= self.client.bars(OPTION_BARS, contracts[i : i + CONTRACTS_PER_CALL], **window)
        times = {
            c: [
                (pd.Timestamp(b["t"]).tz_convert("America/New_York").tz_localize(None), b)
                for b in r
            ]
            for c, r in bars.items()
        }
        out = {}
        for contract, minute in asks:
            until = minute + pd.Timedelta(minutes=FILL_WINDOW_MIN)
            hit = next((b for t, b in times.get(contract, []) if minute <= t <= until), None)
            out[contract, minute] = (
                (float(hit["h"]), float(hit["l"]), float(hit["c"])) if hit else None
            )
        return out

    def closes(self, spans: dict[str, tuple[pd.Timestamp, pd.Timestamp]]) -> dict:
        """{contract: {day: last price}} over each contract's span of days."""
        missing = {}
        for contract, (first, last) in spans.items():
            row = self._db.execute(
                "select first, last from asked where contract = ?", (contract,)
            ).fetchone()
            a, b = first.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d")
            if row is None or a < row[0] or b > row[1]:
                a, b = (min(a, row[0]), max(b, row[1])) if row else (a, b)
                missing.setdefault(contract[-15:-9], []).append((contract, a, b))
        if missing and self.client is None:
            raise RuntimeError(
                "some option prices aren't saved, and there's no way to look them up"
            )
        jobs = [
            asks[i : i + CONTRACTS_PER_CALL]
            for asks in missing.values()
            for i in range(0, len(asks), CONTRACTS_PER_CALL)
        ]
        with ThreadPoolExecutor(WORKERS) as pool:
            for job, bars in zip(jobs, pool.map(self._some_closes, jobs), strict=True):
                self._db.executemany(
                    "insert or replace into closes values (?, ?, ?)",
                    [(c, b["t"][:10], float(b["c"])) for c, rows in bars.items() for b in rows],
                )
                self._db.executemany("insert or replace into asked values (?, ?, ?)", job)
                self._db.commit()
        out = {}
        for contract, (first, last) in spans.items():
            rows = self._db.execute(
                "select day, close from closes where contract = ? and day between ? and ?",
                (contract, first.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d")),
            )
            out[contract] = {pd.Timestamp(d): c for d, c in rows}
        return out

    def _some_closes(self, job) -> dict:
        start = min(a for _, a, _ in job)
        end = (pd.Timestamp(max(b for _, _, b in job)) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        return self.client.bars(
            OPTION_BARS, [c for c, _, _ in job], timeframe="1Day", start=start, end=end
        )


def _utc(minute: pd.Timestamp) -> str:
    return minute.tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
