"""Real option prices every 15 minutes, for the options Big bets would have bought. Kept in a
small database, so nothing is asked for twice."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from trading.options.engine.alpaca_data import OPTION_BARS

CONTRACTS_PER_CALL = 100
WORKERS = 6
COLUMNS = ("high", "low", "price", "volume")  # price: the average paid in those 15 minutes


class BetPrices:
    def __init__(self, client, path: Path | str = ":memory:"):
        self.client = client
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.execute(
            "create table if not exists bars (contract text primary key, first text, last text, "
            "rows text) without rowid"
        )

    def paths(self, spans: dict[str, tuple[pd.Timestamp, pd.Timestamp]]) -> dict:
        """{contract: its 15-minute prices} from its first day to its last one. Empty when nobody
        traded it."""
        out, missing = {}, {}
        for contract, (first, last) in spans.items():
            a, b = first.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d")
            row = self._db.execute(
                "select first, last, rows from bars where contract = ?", (contract,)
            ).fetchone()
            if row and row[0] <= a and row[1] >= b:
                out[contract] = _table(json.loads(row[2]))
            else:
                if row:
                    a, b = min(a, row[0]), max(b, row[1])
                missing.setdefault(contract[-15:-9], []).append((contract, a, b))
        jobs = [
            asks[i : i + CONTRACTS_PER_CALL]
            for _, asks in sorted(missing.items())
            for i in range(0, len(asks), CONTRACTS_PER_CALL)
        ]
        if jobs and self.client is None:
            raise RuntimeError("some option prices aren't saved, and there's no way to ask")
        with ThreadPoolExecutor(WORKERS) as pool:
            for job, bars in zip(jobs, pool.map(self._ask, jobs), strict=True):
                for contract, a, b in job:
                    rows = [
                        [x["t"], x["h"], x["l"], x.get("vw") or x["c"], x["v"]]
                        for x in bars.get(contract, [])
                    ]
                    self._db.execute(
                        "insert or replace into bars values (?, ?, ?, ?)",
                        (contract, a, b, json.dumps(rows)),
                    )
                    out[contract] = _table(rows)
                self._db.commit()
        return out

    def _ask(self, job) -> dict:
        start = min(a for _, a, _ in job)
        end = (pd.Timestamp(max(b for _, _, b in job)) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        return self.client.bars(
            OPTION_BARS, [c for c, _, _ in job], timeframe="15Min", start=start, end=end
        )


def _table(rows) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=list(COLUMNS), index=pd.DatetimeIndex([]), dtype=float)
    times = pd.to_datetime([r[0] for r in rows], utc=True)
    index = times.tz_convert("America/New_York").tz_localize(None)
    return pd.DataFrame([r[1:] for r in rows], index=index, columns=list(COLUMNS), dtype=float)
