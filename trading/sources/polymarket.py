"""Polymarket odds on the Fed's next rate decision: the crowd's probability of a cut or a hike.

For every Fed decision event Polymarket has listed, the collector reads the daily price of each
"Yes" outcome, then builds one continuous series: on each day, the odds for the NEXT meeting
(the soonest event that hadn't ended yet). Prices from day d are dated d + 1, the first day a
strategy could act on them. Free and keyless; price history goes back to late 2022.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from datetime import UTC, date, datetime, timedelta

import pandas as pd

from trading.sources.base import Collector

SEARCH = "https://gamma-api.polymarket.com/public-search"
HISTORY = "https://clob.polymarket.com/prices-history"
USER_AGENT = "agent-trading-desk-collector/0.1"
QUERIES = ("fed decision", "fed interest rates")
MAX_PAGES = 15
FIRST_MEETING = pd.Timestamp("2022-11-01")  # price history starts around here
LOOKBACK_DAYS = 120  # how far before a meeting to fetch odds when windows are needed

CUT = re.compile(r"\bfed\b.*\b(decrease|cut)s?\b.*\brates?\b", re.I)
HIKE = re.compile(r"\bfed\b.*\b(increase|hike|raise)s?\b.*\brates?\b", re.I)


def _get(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _as_list(value) -> list:
    if isinstance(value, list):
        return value
    try:
        return json.loads(value or "[]")
    except json.JSONDecodeError:
        return []


def fed_markets(events: list[dict]) -> list[dict]:
    """One row per Fed cut/hike market: its event, meeting date, kind and Yes token."""
    rows, seen = [], set()
    for event in events:
        for m in event.get("markets") or []:
            question = m.get("question") or ""
            kind = "cut" if CUT.search(question) else "hike" if HIKE.search(question) else None
            end = m.get("endDate") or event.get("endDate")
            outcomes = _as_list(m.get("outcomes"))
            tokens = _as_list(m.get("clobTokenIds"))
            if not kind or not end or "Yes" not in outcomes or len(tokens) != len(outcomes):
                continue
            token = tokens[outcomes.index("Yes")]
            if token in seen:
                continue
            seen.add(token)
            meeting = pd.Timestamp(end)
            if meeting.tzinfo is not None:
                meeting = meeting.tz_convert(None)
            rows.append(
                {
                    "event": str(event.get("id") or event.get("slug") or end),
                    "meeting": meeting.normalize(),
                    "kind": kind,
                    "token": token,
                }
            )
    return rows


def daily_prices(history: dict) -> pd.Series:
    points = history.get("history") or []
    if not points:
        return pd.Series(dtype=float)
    s = pd.Series(
        [float(p["p"]) for p in points],
        index=[datetime.fromtimestamp(int(p["t"]), UTC).date() for p in points],
    )
    s.index = pd.to_datetime(s.index)
    return s.groupby(level=0).last()


def front_meeting_series(markets: list[dict], prices: dict[str, pd.Series]) -> pd.DataFrame:
    """Rows of (date, field, value): each day's odds for the next meeting, dated a day later."""
    table = []
    for m in markets:
        p = prices.get(m["token"])
        if p is None or p.empty:
            continue
        for day, value in p.items():
            if day <= m["meeting"]:
                table.append((day, m["meeting"], m["event"], m["kind"], value))
    if not table:
        return pd.DataFrame(columns=["date", "symbol", "field", "value"])
    df = pd.DataFrame(table, columns=["day", "meeting", "event", "kind", "value"])
    # Several cut markets per meeting (25 bps, 50+ bps): add them up.
    per_event = df.groupby(["day", "meeting", "event", "kind"])["value"].sum().unstack("kind")
    per_event = per_event.reset_index().sort_values(["day", "meeting"])
    front = per_event.groupby("day").first()
    rows = []
    for day, r in front.iterrows():
        for kind in ("cut", "hike"):
            if kind in front.columns and pd.notna(r.get(kind)):
                rows.append(
                    {
                        "date": day + timedelta(days=1),
                        "symbol": "*",
                        "field": f"fed_{kind}",
                        "value": round(float(min(r[kind], 1.0)), 4),
                    }
                )
    return pd.DataFrame(rows, columns=["date", "symbol", "field", "value"])


class PolymarketFed(Collector):
    def __init__(self, get=_get):
        super().__init__(
            name="poly",
            description="Polymarket crowd odds for the Fed's next rate decision (whole market)",
            history="from late 2022, free, no key",
            fields={
                "fed_cut": "probability (0 to 1) that the Fed cuts rates at its next meeting",
                "fed_hike": "probability (0 to 1) that the Fed raises rates at its next meeting",
            },
        )
        self._get = get

    def _events(self) -> list[dict]:
        events = []
        for q in QUERIES:
            for page in range(1, MAX_PAGES + 1):
                params = {
                    "q": q,
                    "page": page,
                    "limit_per_type": 50,
                    "keep_closed_markets": 1,
                }
                data = self._get(f"{SEARCH}?{urllib.parse.urlencode(params)}")
                events += data.get("events") or []
                if not (data.get("pagination") or {}).get("hasMore"):
                    break
        return events

    def _history(self, token: str, meeting: pd.Timestamp) -> tuple[pd.Series, str]:
        """Daily prices for one token. Resolved markets often return nothing for
        interval=max, so fall back to explicit 15-day windows before the meeting."""
        query = {"market": token, "interval": "max", "fidelity": 720}
        prices = daily_prices(self._get(f"{HISTORY}?{urllib.parse.urlencode(query)}"))
        if not prices.empty:
            return prices, "max"
        pieces = []
        stop = meeting + pd.Timedelta(days=1)
        t = stop - pd.Timedelta(days=LOOKBACK_DAYS)
        while t < stop:
            t2 = min(t + pd.Timedelta(days=15), stop)
            query = {
                "market": token,
                "startTs": int(t.tz_localize(UTC).timestamp()),
                "endTs": int(t2.tz_localize(UTC).timestamp()),
                "fidelity": 60,
            }
            pieces.append(daily_prices(self._get(f"{HISTORY}?{urllib.parse.urlencode(query)}")))
            t = t2
        pieces = [p for p in pieces if not p.empty]
        if not pieces:
            return pd.Series(dtype=float), "empty"
        joined = pd.concat(pieces).sort_index()
        return joined.groupby(level=0).last(), "windows"

    def fetch(self, start: date, end: date, symbols: list[str]) -> pd.DataFrame:
        self.errors = []
        markets = [m for m in fed_markets(self._events()) if m["meeting"] >= FIRST_MEETING]
        prices, how = {}, {"max": 0, "windows": 0, "empty": 0, "failed": 0}
        for m in markets:
            try:
                series, method = self._history(m["token"], m["meeting"])
                prices[m["token"]] = series
                how[method] += 1
            except Exception as exc:
                how["failed"] += 1
                if len(self.errors) < 3:
                    self.errors.append(
                        f"prices for a {m['meeting'].date()} market: {str(exc)[:80]}"
                    )
        summary = ", ".join(f"{k} {v}" for k, v in how.items())
        rows = front_meeting_series(markets, prices)
        if rows.empty:
            detail = "; ".join(self.errors)
            raise RuntimeError(f"no Fed odds from {len(markets)} markets ({summary}) {detail}")
        self.errors.append(f"price downloads: {summary}")
        rows = rows[(rows["date"] >= pd.Timestamp(start)) & (rows["date"] <= pd.Timestamp(end))]
        return rows.reset_index(drop=True)
