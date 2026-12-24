"""Live prices for the trading program: the last 20 days of minutes, topped up every minute,
and the current buying and selling price of any option. All from Alpaca's free plan."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from trading.options.engine.alpaca_data import (
    OPTION_CONTRACTS,
    OPTION_QUOTES,
    STOCK_BARS,
    AlpacaData,
)
from trading.options.engine.market import (
    FULL_DAY,
    MARKET,
    OPEN,
    SYMBOLS,
    add_context,
    minute_grid,
    on_grid,
    to_frame,
)
from trading.options.strategies.interface import LOOKBACK_DAYS

MAX_QUOTE_AGE_S = 60  # quiet options go many seconds without a new price; an older one is not used
MAX_BAR_AGE_MIN = 3


class Feed:
    def __init__(self, client: AlpacaData, iv: pd.DataFrame, symbols=SYMBOLS):
        self.client = client
        self.iv = iv
        self.symbols = tuple(symbols)
        self.day_minutes = FULL_DAY
        self.max_quote_age = MAX_QUOTE_AGE_S
        self._bars: dict[str, pd.DataFrame] = {}
        self._expiries: dict[str, dict[str, list[float]]] = {}

    def start_day(self, now: datetime, day_minutes: int) -> None:
        """Load history and today's listed contracts, before the open."""
        self.day_minutes = day_minutes
        start = (now - timedelta(days=int(LOOKBACK_DAYS * 7 / 5) + 6)).date().isoformat()
        got = self.client.bars(
            STOCK_BARS, list(self.symbols), timeframe="1Min", start=start, feed="iex",
            adjustment="split", end=_recent(now),
        )  # fmt: skip
        self._bars = {s: to_frame(got.get(s, [])) for s in self.symbols}
        self._expiries = self._listed(now)

    def _listed(self, now) -> dict:
        kinds: dict = {}
        for page in self.client.pages(
            OPTION_CONTRACTS,
            underlying_symbols=",".join(self.symbols),
            status="active",
            expiration_date_gte=now.date().isoformat(),
            expiration_date_lte=(now + timedelta(days=60)).date().isoformat(),
            limit=10_000,
        ):
            for c in page.get("option_contracts") or []:
                if c["root_symbol"] == c["underlying_symbol"] and c.get("tradable", True):
                    key = (c["underlying_symbol"], c["expiration_date"])
                    kinds.setdefault(key, {"call": set(), "put": set()})[c["type"]].add(
                        float(c["strike_price"])
                    )
        out: dict = {s: {} for s in self.symbols}
        for (symbol, expiry), sides in sorted(kinds.items()):
            out[symbol][expiry] = sorted(sides["call"] & sides["put"])
        return out

    def refresh(self, now: datetime) -> bool:
        """Add the newest finished minutes. False if the prices look stuck."""
        newest = max(df.index[-1] for df in self._bars.values() if len(df))
        start = newest.tz_localize("America/New_York").tz_convert("UTC") - pd.Timedelta(minutes=5)
        got = self.client.bars(
            STOCK_BARS,
            list(self.symbols),
            timeframe="1Min",
            start=start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            feed="iex",
            adjustment="split",
        )
        this_minute = _new_york(now).floor("min")
        for symbol, rows in got.items():
            fresh = to_frame(rows)
            fresh = fresh[fresh.index < this_minute]
            old = self._bars[symbol]
            self._bars[symbol] = pd.concat([old[~old.index.isin(fresh.index)], fresh]).sort_index()
        last = self._bars[MARKET].index[-1]
        return this_minute - last <= pd.Timedelta(minutes=MAX_BAR_AGE_MIN)

    def tables(self) -> dict[str, pd.DataFrame]:
        """What each strategy sees now: 20 full days plus today, up to the last minute."""
        market = self._bars[MARKET]
        today = market.index[-1].normalize()
        days = market.index.normalize().unique()[-(LOOKBACK_DAYS + 1) :]
        grid = minute_grid(market[(market.index >= days[0]) & (market.index < today)])
        so_far = pd.date_range(today + OPEN, market.index[-1], freq="min")
        grid = grid.append(so_far) if len(grid) else so_far
        plain = {s: on_grid(df, grid).bfill() for s, df in self._bars.items() if len(df)}
        close = plain[MARKET]["close"]
        return {
            s: add_context(
                df, close, self.iv[s] if s in self.iv else None, last_day_minutes=self.day_minutes
            )
            for s, df in plain.items()
        }

    def expiries(self, symbol: str) -> dict[str, list[float]]:
        return self._expiries.get(symbol, {})

    def quotes(self, contracts: list[str], now: datetime) -> dict[str, tuple[float, float]]:
        """{contract: (price to sell at, price to buy at)}, leaving out missing or old ones."""
        if not contracts:
            return {}
        out = {}
        for i in range(0, len(contracts), 100):
            page = self.client.get(
                OPTION_QUOTES, symbols=",".join(contracts[i : i + 100]), feed="indicative"
            )
            for name, q in (page.get("quotes") or {}).items():
                age = (pd.Timestamp(now) - pd.Timestamp(q["t"])).total_seconds()
                if age <= self.max_quote_age and q["ap"] > 0:
                    out[name] = (float(q["bp"]), float(q["ap"]))
        return out


def _new_york(now: datetime) -> pd.Timestamp:
    return pd.Timestamp(now.astimezone(UTC)).tz_convert("America/New_York").tz_localize(None)


def _recent(now: datetime) -> str:
    return now.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
