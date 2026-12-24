"""Everything the options desk tests on: minute prices of 21 stocks, which option contracts
were listed, each stock's implied volatility, and real option prices since February 2024.

Stock minutes are saved once and topped up each run. Option prices are far too many to save
(hundreds of millions), so they're looked up only for the contracts and minutes a backtest
trades, and each answer is kept (see quotes.py).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from trading.options.engine import black_scholes
from trading.options.engine.alpaca_data import (
    OPTION_BARS,
    OPTION_CONTRACTS,
    STOCK_BARS,
    AlpacaData,
)
from trading.options.structures import Contract, nearest

MARKET = "SPY"
# 20 big stocks whose options trade heavily, plus SPY (a fund that holds the 500 biggest US
# companies). A few cheap ones (F, PFE, BAC, INTC) leave room for positions backed by shares.
SYMBOLS = (
    "SPY",
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "AMD",
    "INTC",
    "MU",
    "NFLX",
    "JPM",
    "BAC",
    "XOM",
    "DIS",
    "BA",
    "WMT",
    "SHOP",
    "PFE",
    "F",
)
FIRST_DAY = date(2024, 2, 1)  # Alpaca's option prices start here
NEW_YORK = ZoneInfo("America/New_York")
OPEN = pd.Timedelta(hours=9, minutes=30)
FULL_DAY, HALF_DAY = 390, 210  # minutes in a normal day and in a day that closes at 1 PM
FIELDS = ("open", "high", "low", "close", "volume")
IV_DAYS = 30  # implied volatility is measured on options about this many days out
IV_STRIKES = 6  # how many strikes to try, closest to the stock's price first
IV_RANK_DAYS = 252
IV_RANK_MIN = 60


@dataclass
class OptionsMarket:
    """Prices and lookups for one test run. Minute tables share one index."""

    minutes: dict[str, pd.DataFrame]  # stock -> open, high, low, close, volume per minute
    expiries: dict[str, dict[str, list[float]]]  # stock -> expiry -> strikes listed
    iv: pd.DataFrame  # days x stocks: implied volatility at each day's close
    quotes: object  # see quotes.Quotes
    first: dict[str, pd.Timestamp] = field(default_factory=dict)  # first usable day per stock
    _bars: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)
    _packed: dict[str, dict] = field(default_factory=dict, repr=False)

    @property
    def index(self) -> pd.DatetimeIndex:
        return next(iter(self.minutes.values())).index

    def days(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.index.normalize().unique(), name="date")

    def closes(self) -> pd.DataFrame:
        """Each day's last price per stock."""
        table = pd.DataFrame({s: df["close"] for s, df in self.minutes.items()})
        out = table.groupby(table.index.normalize()).last()
        out.index.name = "date"
        return out

    def bars_for(self, symbol: str) -> pd.DataFrame:
        """The table a strategy sees for one stock. Every column uses only the past."""
        if symbol not in self._bars:
            self._bars[symbol] = add_context(
                self.minutes[symbol],
                self.minutes[MARKET]["close"],
                self.iv[symbol] if symbol in self.iv else None,
            )
        return self._bars[symbol]

    def packed(self, symbol: str) -> dict:
        """bars_for, ready to send to the sandbox. Kept, since every strategy needs it."""
        if symbol not in self._packed:
            from trading.options.engine.evaluate import pack

            self._packed[symbol] = pack(self.bars_for(symbol))
        return self._packed[symbol]

    def expiry_for(self, symbol: str, day: pd.Timestamp, days_out: int) -> str | None:
        """The first listed expiry at least days_out calendar days after `day`."""
        earliest = (day + pd.Timedelta(days=days_out)).strftime("%Y-%m-%d")
        latest = (day + pd.Timedelta(days=days_out + 10)).strftime("%Y-%m-%d")
        for expiry in self.expiries.get(symbol, {}):
            if earliest <= expiry <= latest:
                return expiry
        return None

    def volatility(self, symbol: str, day: pd.Timestamp) -> float:
        """The implied volatility known on the morning of `day`: the last close before it."""
        if symbol in self.iv:
            known = self.iv[symbol].loc[: day - pd.Timedelta(days=1)].dropna()
            if len(known):
                return float(known.iloc[-1])
        return 0.35


def add_context(
    df: pd.DataFrame,
    market_close: pd.Series,
    iv: pd.Series | None = None,
    *,
    last_day_minutes: int | None = None,
) -> pd.DataFrame:
    """Add the day, market and implied volatility columns to one stock's minutes.

    last_day_minutes: how long the last day is, when it isn't over yet (the live program).
    """
    out = df.copy()
    day = out.index.normalize()
    groups = out.groupby(day)
    out["day_open"] = groups["open"].transform("first")
    daily_close = groups["close"].last()
    out["prev_close"] = daily_close.shift(1).reindex(day).to_numpy()
    length = groups["close"].transform("size").astype(float)
    if last_day_minutes is not None:
        length[day == day[-1]] = last_day_minutes
    out["minutes_left"] = length - groups.cumcount() - 1.0
    out["mkt_close"] = market_close.reindex(out.index)
    if iv is not None and len(iv):
        rank = iv.rolling(IV_RANK_DAYS, min_periods=IV_RANK_MIN).rank(pct=True)
        # Yesterday's value: today's is only known after the close.
        table = pd.DataFrame({"iv": iv, "iv_rank": rank}).reindex(daily_close.index).ffill()
        table = table.shift(1)
        out["iv"] = table["iv"].reindex(day).to_numpy()
        out["iv_rank"] = table["iv_rank"].reindex(day).to_numpy()
    else:
        out["iv"] = np.nan
        out["iv_rank"] = np.nan
    return out


# ---------- building the minute tables ----------


def to_frame(rows: list[dict]) -> pd.DataFrame:
    """Alpaca bars as a table on New York time, regular hours only."""
    if not rows:
        return pd.DataFrame(columns=list(FIELDS), index=pd.DatetimeIndex([]), dtype=float)
    times = pd.to_datetime([r["t"] for r in rows], utc=True).tz_convert(NEW_YORK).tz_localize(None)
    names = dict(zip(FIELDS, "ohlcv", strict=True))
    df = pd.DataFrame({f: [float(r[k]) for r in rows] for f, k in names.items()}, index=times)
    clock = df.index - df.index.normalize()
    return df[(clock >= OPEN) & (clock < OPEN + pd.Timedelta(minutes=FULL_DAY))]


def minute_grid(market: pd.DataFrame) -> pd.DatetimeIndex:
    """Every minute the market was open, from the days SPY traded. A day where SPY stopped
    trading by 1 PM is a half day."""
    parts = []
    for day, last in market.groupby(market.index.normalize()).apply(lambda d: d.index[-1]).items():
        half = last - day <= pd.Timedelta(hours=13)
        parts.append(pd.date_range(day + OPEN, periods=HALF_DAY if half else FULL_DAY, freq="min"))
    return pd.DatetimeIndex(np.concatenate(parts), name="time") if parts else pd.DatetimeIndex([])


def on_grid(df: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Fill minutes with no trade: the price stays, the volume is 0."""
    out = df[~df.index.duplicated(keep="last")].reindex(grid)
    close = out["close"].ffill()
    for name in ("open", "high", "low"):
        out[name] = out[name].fillna(close)
    out["close"] = close
    out["volume"] = out["volume"].fillna(0.0)
    out.index.name = "time"
    return out


def load_minutes(
    client: AlpacaData | None, folder: Path, symbols=SYMBOLS, *, now: datetime | None = None
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.Timestamp]]:
    """(minutes per stock, first usable day per stock), topped up with every finished day.

    A stock that split since 2024 is used only from the split on, since its old option
    contracts had different strikes.
    """
    now = now or datetime.now(UTC)
    ny = now.astimezone(NEW_YORK)
    last_day = ny.date() if ny.hour * 60 + ny.minute >= 16 * 60 + 20 else ny.date() - timedelta(1)
    folder.mkdir(parents=True, exist_ok=True)
    raw, first = {}, {}
    for symbol in symbols:
        path = folder / f"{symbol}.csv.gz"  # not pickle: loading one can run code
        saved = (
            pd.read_csv(
                path, index_col="time", parse_dates=True, dtype=dict.fromkeys(FIELDS, "float32")
            )
            if path.exists()
            else None
        )
        start = FIRST_DAY if saved is None else saved.index[-1].date() + timedelta(1)
        if client is not None and start <= last_day:
            rows = client.bars(
                STOCK_BARS,
                [symbol],
                timeframe="1Min",
                start=start.isoformat(),
                end=(last_day + timedelta(1)).isoformat(),
                feed="iex",
                adjustment="raw",
            ).get(symbol, [])
            new = to_frame(rows).astype("float32")
            new = new[new.index < pd.Timestamp(last_day) + pd.Timedelta(days=1)]
            saved = new if saved is None else pd.concat([saved, new])
            saved.to_csv(path, index_label="time")
        if saved is None:
            raise RuntimeError(f"no saved minutes for {symbol} and no client to download them")
        raw[symbol] = saved
    grid = minute_grid(raw[MARKET])
    out = {}
    for symbol, df in raw.items():
        first[symbol] = after_last_split(df)
        out[symbol] = on_grid(df.astype(float), grid).bfill()
    return out, first


def after_last_split(df: pd.DataFrame) -> pd.Timestamp:
    """The day after the last overnight jump that only a stock split explains."""
    days = df.groupby(df.index.normalize())
    opens, closes = days["open"].first(), days["close"].last()
    jump = (opens / closes.shift(1)).dropna()
    splits = jump[(jump < 0.55) | (jump > 1.9)]
    return splits.index[-1] if len(splits) else df.index[0].normalize()


# ---------- listed contracts ----------


def load_expiries(
    client: AlpacaData | None, folder: Path, symbols=SYMBOLS, *, today: date | None = None
) -> dict[str, dict[str, list[float]]]:
    """{stock: {expiry: strikes}} for every expiry since 2024, where both a call and a put
    were listed. Past months are saved; months still open are asked for again."""
    today = today or date.today()
    path = folder / "contracts.json"
    book = json.loads(path.read_text("utf-8")) if path.exists() else {}
    done = book.get("months", [])
    out = book.get("expiries", {s: {} for s in symbols})
    if client is not None:
        month = pd.Period(FIRST_DAY, "M")
        while month.start_time.date() <= today + timedelta(days=60):
            name = str(month)
            if name not in done:
                _month_of_contracts(client, month, list(symbols), out)
                if month.end_time.date() < today:
                    done.append(name)
            month += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"months": done, "expiries": out}), encoding="utf-8")
    return {s: dict(sorted(out.get(s, {}).items())) for s in symbols}


def _month_of_contracts(client, month, symbols, out) -> None:
    kinds: dict[tuple[str, str], dict[str, set]] = {}
    for status in ("inactive", "active"):
        for page in client.pages(
            OPTION_CONTRACTS,
            underlying_symbols=",".join(symbols),
            status=status,
            expiration_date_gte=month.start_time.date().isoformat(),
            expiration_date_lte=month.end_time.date().isoformat(),
            limit=10_000,
        ):
            for c in page.get("option_contracts") or []:
                # Odd contracts left over from splits and mergers have another root or size.
                if c["root_symbol"] != c["underlying_symbol"] or str(c.get("size")) != "100":
                    continue
                key = (c["underlying_symbol"], c["expiration_date"])
                kinds.setdefault(key, {"call": set(), "put": set()})[c["type"]].add(
                    float(c["strike_price"])
                )
    for (symbol, expiry), sides in kinds.items():
        out.setdefault(symbol, {})[expiry] = sorted(sides["call"] & sides["put"])


# ---------- implied volatility ----------


def load_iv(
    client: AlpacaData | None,
    folder: Path,
    closes: pd.DataFrame,
    expiries: dict[str, dict[str, list[float]]],
    first: dict[str, pd.Timestamp],
) -> pd.DataFrame:
    """Implied volatility at each day's close: the average of the call and the put nearest to
    the stock's price, on the monthly expiry closest to 30 days out."""
    path = folder / "iv.csv"
    saved = (
        pd.read_csv(path, index_col="date", parse_dates=True)
        if path.exists()
        else pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    )
    todo = closes.index.difference(saved.index)
    if client is not None and len(todo):
        fresh = measure_iv(client.bars, closes.loc[todo], expiries, first)
        saved = pd.concat([saved, fresh]).sort_index()
        path.parent.mkdir(parents=True, exist_ok=True)
        saved.round(4).to_csv(path)
    return saved


def measure_iv(
    get_bars: Callable, closes: pd.DataFrame, expiries: dict, first: dict[str, pd.Timestamp]
) -> pd.DataFrame:
    wanted: dict[str, list[tuple[pd.Timestamp, str, Contract]]] = {}
    for symbol in closes.columns:
        listed = expiries.get(symbol, {})
        monthly = {e: k for e, k in listed.items() if k and _is_monthly(e, listed)}
        for day, stock in closes[symbol].items():
            if day < first.get(symbol, day):
                continue
            ahead = {e: abs((pd.Timestamp(e) - day).days - IV_DAYS) for e in monthly}
            ahead = {e: gap for e, gap in ahead.items() if gap <= 20}
            if not ahead:
                continue
            expiry = min(ahead, key=ahead.get)
            pairs = [
                [Contract(symbol, expiry, kind, k) for kind in "CP"]
                for k in nearest(monthly[expiry], stock, IV_STRIKES)
            ]
            wanted.setdefault(expiry, []).append((day, symbol, pairs))
    out = pd.DataFrame(index=closes.index, columns=closes.columns, dtype=float)
    for rows in wanted.values():
        contracts = sorted({c.symbol for _, _, pairs in rows for pair in pairs for c in pair})
        start = min(day for day, _, _ in rows).strftime("%Y-%m-%d")
        end = (max(day for day, _, _ in rows) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        daily: dict[str, dict[str, float]] = {}
        for i in range(0, len(contracts), 100):
            got = get_bars(
                OPTION_BARS, contracts[i : i + 100], timeframe="1Day", start=start, end=end
            )
            for name, bars in got.items():
                daily[name] = {b["t"][:10]: float(b["c"]) for b in bars}
        for day, symbol, pairs in rows:
            stock, days = (
                float(closes.loc[day, symbol]),
                (pd.Timestamp(pairs[0][0].expiry) - day).days,
            )
            name = day.strftime("%Y-%m-%d")
            for pair in pairs:  # the closest strike that traded that day, both ways
                prices = [daily.get(c.symbol, {}).get(name) for c in pair]
                if None in prices:
                    continue
                ivs = [
                    black_scholes.implied_volatility(c.kind, price, stock, c.strike, days)
                    for c, price in zip(pair, prices, strict=True)
                ]
                if None not in ivs:
                    out.loc[day, symbol] = sum(ivs) / len(ivs)
                    break
    return out


def _is_monthly(expiry: str, listed) -> bool:
    """The third Friday of the month, or the Thursday before it when that Friday is a holiday."""
    day = pd.Timestamp(expiry)
    if day.day_of_week == 4:
        return 15 <= day.day <= 21
    friday = (day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return day.day_of_week == 3 and 14 <= day.day <= 20 and friday not in listed


def load_market(client: AlpacaData | None, folder: Path = Path("data/options")) -> OptionsMarket:
    from trading.options.engine.quotes import Quotes

    minutes, first = load_minutes(client, folder / "minutes")
    expiries = load_expiries(client, folder)
    quotes = Quotes(client, folder / "quotes.db")
    market = OptionsMarket(minutes, expiries, pd.DataFrame(), quotes, first)
    market.iv = load_iv(client, folder, market.closes(), expiries, first)
    return market
