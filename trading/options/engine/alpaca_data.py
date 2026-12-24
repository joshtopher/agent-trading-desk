"""Read stock and option prices from Alpaca's free data plan, politely.

One small client for the three addresses this desk needs. It stays under the free plan's 200
calls a minute, follows pages, and waits when told to slow down.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

STOCK_BARS = "https://data.alpaca.markets/v2/stocks/bars"
OPTION_BARS = "https://data.alpaca.markets/v1beta1/options/bars"
OPTION_QUOTES = "https://data.alpaca.markets/v1beta1/options/quotes/latest"
OPTION_CONTRACTS = "https://paper-api.alpaca.markets/v2/options/contracts"
CALLS_A_MINUTE = 190
RETRY_WAITS_S = (2, 10, 30, 60)
# The free plan refuses a request that touches the last 15 minutes of option trades.
OPTION_DELAY = timedelta(minutes=16)


def before_the_delay(end: str, now: datetime | None = None) -> str:
    """`end`, moved back if it reaches into the delay. A plain day means all of that day."""
    latest = (now or datetime.now(UTC)) - OPTION_DELAY
    asked = datetime.fromisoformat(end)
    if len(end) == 10:
        asked = datetime.combine(asked, datetime.max.time())
    if asked.tzinfo is None:
        asked = asked.replace(tzinfo=UTC)
    return min(asked, latest).strftime("%Y-%m-%dT%H:%M:%SZ")


class AlpacaData:
    def __init__(self, key: str, secret: str, calls_a_minute: int = CALLS_A_MINUTE):
        self._headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self._limit = calls_a_minute
        self._sent: deque[float] = deque()
        self._lock = threading.Lock()
        self.calls = 0

    def _wait_turn(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self._sent and now - self._sent[0] > 60:
                    self._sent.popleft()
                if len(self._sent) < self._limit:
                    self._sent.append(now)
                    self.calls += 1
                    return
                wait = 60 - (now - self._sent[0])
            time.sleep(max(wait, 0.05))

    def get(self, url: str, **params) -> dict:
        query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        request = urllib.request.Request(f"{url}?{query}", headers=self._headers)
        for wait in (*RETRY_WAITS_S, None):
            self._wait_turn()
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    return json.load(response)
            except urllib.error.HTTPError as err:
                if err.code not in (429, 500, 502, 503, 504) or wait is None:
                    body = err.read()[:200].decode("utf-8", "replace")
                    raise RuntimeError(f"Alpaca answered {err.code}: {body}") from None
            except OSError:
                if wait is None:
                    raise
            time.sleep(wait)
        raise RuntimeError("unreachable")

    def pages(self, url: str, **params) -> Iterator[dict]:
        token = None
        while True:
            page = self.get(url, **params, page_token=token)
            yield page
            token = page.get("next_page_token")
            if not token:
                return

    def bars(self, url: str, symbols: list[str], **params) -> dict[str, list[dict]]:
        """{symbol: its bars}, oldest first, across every page."""
        if url == OPTION_BARS and "end" in params:
            params["end"] = before_the_delay(params["end"])
        out: dict[str, list[dict]] = {}
        for page in self.pages(url, symbols=",".join(symbols), limit=10_000, **params):
            for symbol, rows in (page.get("bars") or {}).items():
                out.setdefault(symbol, []).extend(rows)
        return out
