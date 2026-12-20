"""Stock trades that members of the US House disclosed, from the free House Stock Watcher data.

Members have up to 45 days to disclose a trade, so each trade is dated by its DISCLOSURE
date, the first day the public could know. For each stock and day the collector counts the
purchases and the sales disclosed over the previous 30 days.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import date

import pandas as pd

from trading.sources.base import Collector

URL = "https://house-stock-watcher-data.s3-us-west-2.amazonaws.com/data/all_transactions.json"
USER_AGENT = "agent-trading-desk-collector/0.1"
WINDOW_DAYS = 30


def _get(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def disclosures(records: list[dict], symbols: list[str]) -> pd.DataFrame:
    """One row per disclosed purchase or sale of a stock we trade: (disclosed, symbol, side)."""
    rows = []
    for r in records:
        ticker = (r.get("ticker") or "").strip().upper()
        if ticker not in symbols:
            continue
        kind = (r.get("type") or "").lower()
        side = "buy" if kind.startswith("purchase") else "sell" if kind.startswith("sale") else None
        disclosed = pd.to_datetime(r.get("disclosure_date"), errors="coerce", format="mixed")
        if side and pd.notna(disclosed):
            rows.append({"disclosed": disclosed.normalize(), "symbol": ticker, "side": side})
    return pd.DataFrame(rows, columns=["disclosed", "symbol", "side"])


def rolling_counts(
    events: pd.DataFrame, start: date, end: date, symbols: list[str]
) -> pd.DataFrame:
    days = pd.date_range(start, end, freq="D")
    rows = []
    for symbol in symbols:
        mine = events[events["symbol"] == symbol]
        for side in ("buy", "sell"):
            daily = mine[mine["side"] == side].groupby("disclosed").size()
            daily = daily.reindex(daily.index.union(days), fill_value=0).sort_index()
            window = daily.rolling(f"{WINDOW_DAYS}D").sum().reindex(days)
            changed = window.ne(window.shift())
            for day, value in window[changed].items():
                rows.append(
                    {"date": day, "symbol": symbol, "field": f"{side}s_30d", "value": float(value)}
                )
    return pd.DataFrame(rows, columns=["date", "symbol", "field", "value"])


class CongressTrades(Collector):
    def __init__(self, get=_get):
        super().__init__(
            name="congress",
            description="stock trades disclosed by members of the US House, by disclosure date",
            history="from 2020 in the community dataset, free, no key",
            fields={
                "buys_30d": "House members' purchases of this stock disclosed in the last 30 days",
                "sells_30d": "House members' sales of this stock disclosed in the last 30 days",
            },
        )
        self._get = get

    def fetch(self, start: date, end: date, symbols: list[str]) -> pd.DataFrame:
        self.errors = []
        events = disclosures(self._get(URL), symbols)
        if events.empty:
            raise RuntimeError("no House trades found for these stocks")
        return rolling_counts(events, start, end, symbols)
