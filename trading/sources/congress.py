"""Stock trades that members of the US House disclosed, from the House Clerk's official filings.

Each year the Clerk publishes a zip with an index of every filing. Periodic transaction
reports (type "P") list a member's trades, one PDF per report. The collector reads the index,
downloads reports it hasn't read yet (newest first, a limited number per run, so the history
fills in over a few runs), pulls each trade's ticker and side out of the PDF text, and caches
what it found in signals/congress_filings.jsonl.

Members have up to 45 days to disclose a trade, so each trade is dated by the report's FILING
date, the first day the public could know. For each stock and day the collector counts the
purchases and sales filed over the previous 30 days. Reports that are scanned handwriting have
no text and are skipped.
"""

from __future__ import annotations

import io
import json
import re
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import defusedxml.ElementTree as ET
import pandas as pd

from trading.sources.base import SIGNALS_DIR, Collector

INDEX = "https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{year}FD.zip"
REPORT = "https://disclosures-clerk.house.gov/public_disc/ptr-pdfs/{year}/{doc}.pdf"
USER_AGENT = "agent-trading-desk-collector/0.1"
FIRST_YEAR = 2020
WINDOW_DAYS = 30
MAX_NEW_REPORTS = 1500  # per run; the rest are read on later runs
CACHE = "congress_filings.jsonl"

# "Apple Inc. - Common Stock (AAPL) [ST] P 01/03/2024 01/10/2024 $1,001 - $15,000"
TRADE = re.compile(
    r"\(([A-Z]{1,5}(?:\.[A-Z])?)\)\s*(?:\[[A-Z]{2,3}\])?\s*(P|S(?:\s*\(partial\))?|E)\s+\d"
)


def _get_bytes(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def parse_index(xml_text: str) -> list[dict]:
    """Periodic transaction reports in one year's index: doc id, year and filing date."""
    rows = []
    for member in ET.fromstring(xml_text).iter("Member"):
        if (member.findtext("FilingType") or "").strip() != "P":
            continue
        doc = (member.findtext("DocID") or "").strip()
        filed = pd.to_datetime(member.findtext("FilingDate"), errors="coerce")
        year = (member.findtext("Year") or "").strip()
        if doc and pd.notna(filed):
            rows.append({"doc": doc, "year": year or str(filed.year), "filed": filed.normalize()})
    return rows


def parse_report_text(text: str) -> list[dict]:
    """Ticker and side of every stock trade in one report's text."""
    trades = []
    for ticker, kind in TRADE.findall(" ".join(text.split())):
        side = "buy" if kind == "P" else "sell" if kind.startswith("S") else None
        if side:
            trades.append({"ticker": ticker, "side": side})
    return trades


def pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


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
    def __init__(self, get=_get_bytes, root: Path = Path(".")):
        super().__init__(
            name="congress",
            description="stock trades disclosed by members of the US House, by filing date",
            history="official House filings from 2020, free, no key",
            fields={
                "buys_30d": "House members' purchases of this stock filed in the last 30 days",
                "sells_30d": "House members' sales of this stock filed in the last 30 days",
            },
        )
        self._get = get
        self.root = root

    def _cache_path(self) -> Path:
        return self.root / SIGNALS_DIR / CACHE

    def _load_cache(self) -> dict[str, dict]:
        path = self._cache_path()
        if not path.exists():
            return {}
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
        return {r["doc"]: r for r in rows}

    def fetch(self, start: date, end: date, symbols: list[str]) -> pd.DataFrame:
        self.errors = []
        cache = self._load_cache()
        reports = []
        for year in range(max(FIRST_YEAR, start.year), end.year + 1):
            try:
                archive = zipfile.ZipFile(io.BytesIO(self._get(INDEX.format(year=year))))
                name = next(n for n in archive.namelist() if n.lower().endswith(".xml"))
                reports += parse_index(archive.read(name).decode("utf-8", errors="replace"))
            except Exception as exc:
                self.errors.append(f"index {year}: {str(exc)[:80]}")
        new = [r for r in reports if r["doc"] not in cache]
        new.sort(key=lambda r: r["filed"], reverse=True)
        read, unreadable = 0, 0
        path = self._cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for r in new[:MAX_NEW_REPORTS]:
                try:
                    text = pdf_text(self._get(REPORT.format(year=r["year"], doc=r["doc"])))
                except Exception:
                    unreadable += 1
                    text = ""
                entry = {
                    "doc": r["doc"],
                    "filed": r["filed"].strftime("%Y-%m-%d"),
                    "trades": parse_report_text(text),
                }
                cache[r["doc"]] = entry
                f.write(json.dumps(entry) + "\n")
                read += 1
        left = max(len(new) - MAX_NEW_REPORTS, 0)
        self.errors.append(
            f"{len(reports)} reports in the index, read {read} new ({unreadable} unreadable), "
            f"{left} left for later runs"
        )
        events = [
            {"disclosed": pd.Timestamp(e["filed"]), "symbol": t["ticker"], "side": t["side"]}
            for e in cache.values()
            for t in e["trades"]
            if t["ticker"] in symbols
        ]
        frame = pd.DataFrame(events, columns=["disclosed", "symbol", "side"])
        if not cache:
            raise RuntimeError("no House reports could be read; " + "; ".join(self.errors))
        return rolling_counts(frame, start, end, symbols)
