"""The "Pentagon pizza index": how busy pizza places near the Pentagon are, against normal.

The idea: late-night food orders spike when the Pentagon is busy with a crisis. PizzINT
(pizzint.watch) reads Google Maps "popular times" for a few nearby pizza places and shows, for
each, how busy it is right now as a percent of usual for that hour.

PizzINT only shows the present moment and keeps no public history, so we build our own:
`collect_pizza.py` saves one snapshot an hour (GitHub Actions, branch `pizza-data`). This
collector turns those snapshots into one row a day. Values from New York day d are dated
d + 1, the first day a strategy could act on them. The series starts the day we started saving.
"""

from __future__ import annotations

import json
import os
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from trading.sources.base import COLUMNS, Collector

API = "https://www.pizzint.watch/api/dashboard-data"
USER_AGENT = "agent-trading-desk-collector/0.1"
SNAPSHOTS = Path(os.environ.get("PIZZA_SNAPSHOTS", "data/pizza_snapshots.jsonl"))
NEW_YORK = ZoneInfo("America/New_York")
STALE_HOURS = 3  # a reading older than this when we saved it is ignored (their feed was down)


def fetch_dashboard() -> dict:
    request = urllib.request.Request(
        API, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def snapshot(payload: dict, now: datetime | None = None) -> dict:
    """The parts of one dashboard reading we keep."""
    now = now or datetime.now(UTC)
    venues = []
    for v in payload.get("data") or []:
        if not isinstance(v, dict):
            continue
        venues.append(
            {
                "id": v.get("place_id"),
                "name": v.get("name"),
                "open": not v.get("is_closed_now", False),
                "busy": v.get("current_popularity"),
                "pct_usual": v.get("percentage_of_usual"),
                "spike": bool(v.get("is_spike")),
                "recorded_at": v.get("recorded_at"),
            }
        )
    extra = {k: payload.get(k) for k in ("defcon_level", "overall_index") if k in payload}
    return {"saved_at": now.isoformat(timespec="seconds"), "venues": venues, **extra}


def _fresh(venue: dict, saved: pd.Timestamp) -> bool:
    seen = pd.to_datetime(venue.get("recorded_at"), utc=True, errors="coerce")
    return pd.notna(seen) and (saved - seen) <= pd.Timedelta(hours=STALE_HOURS)


def daily_rows(snapshots: list[dict]) -> pd.DataFrame:
    """One row per field per New York day, dated the next day."""
    per_reading = []
    for snap in snapshots:
        saved = pd.Timestamp(snap["saved_at"])
        live = [
            v
            for v in snap.get("venues", [])
            if v.get("open") and v.get("pct_usual") and _fresh(v, saved)
        ]
        if not live:
            continue
        per_reading.append(
            {
                "day": saved.tz_convert(NEW_YORK).normalize().tz_localize(None),
                "pct": sum(float(v["pct_usual"]) for v in live) / len(live),
                "spike": any(v.get("spike") for v in live),
            }
        )
    if not per_reading:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(per_reading)
    days = df.groupby("day").agg(
        busy_avg=("pct", "mean"), busy_max=("pct", "max"), spike_hours=("spike", "sum")
    )
    rows = []
    for day, values in days.iterrows():
        for field_name, value in values.items():
            rows.append(
                {
                    "date": day + pd.Timedelta(days=1),
                    "symbol": "*",
                    "field": field_name,
                    "value": float(value),
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)


def read_snapshots(path: Path = SNAPSHOTS) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a half-written line shouldn't stop the rest
    return out


class PizzaIndex(Collector):
    def __init__(self, path: Path | None = None):
        super().__init__(
            name="pizza",
            description="Pentagon pizza index: how busy pizza places near the Pentagon were, vs "
            "normal for the hour (whole market)",
            history="none before we started saving hourly snapshots on Dec 20, 2026",
            fields={
                "busy_avg": "average busyness that day, as % of usual (100 = normal)",
                "busy_max": "busiest hour that day, as % of usual (100 = normal)",
                "spike_hours": "hours that day when a place was flagged as unusually busy",
            },
        )
        self._path = path

    def fetch(self, start, end, symbols) -> pd.DataFrame:
        self.errors = []
        snaps = read_snapshots(self._path or SNAPSHOTS)
        if not snaps:
            raise RuntimeError("no hourly snapshots saved yet")
        return daily_rows(snaps)
