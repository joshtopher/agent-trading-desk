"""Daily bars from Alpaca's free IEX feed, cached to disk as CSV."""

from __future__ import annotations

import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# 100 US stocks, picked by fixed rules (see the README): about half big, widely watched
# companies and half mid-size consumer, travel and retail companies, where outside data like
# attention or Congress trades may matter more. Every one has traded under the same ticker
# since 2018. SPY is a fund that holds the 500 biggest US companies; it stands for "the market".
DEFAULT_SYMBOLS = (
    "AAPL",
    "MSFT",
    "AMZN",
    "GOOGL",
    "META",
    "NVDA",
    "JPM",
    "XOM",
    "JNJ",
    "SPY",
    "TSLA",
    "V",
    "MA",
    "UNH",
    "HD",
    "PG",
    "KO",
    "PEP",
    "COST",
    "WMT",
    "DIS",
    "NFLX",
    "AMD",
    "INTC",
    "CSCO",
    "ORCL",
    "CRM",
    "ADBE",
    "BA",
    "CAT",
    "GS",
    "BAC",
    "WFC",
    "CVX",
    "PFE",
    "MRK",
    "ABBV",
    "LLY",
    "NKE",
    "MCD",
    "SBUX",
    "PYPL",
    "ETSY",
    "ROKU",
    "LULU",
    "CMG",
    "F",
    "GM",
    "AAL",
    "DAL",
    "CCL",
    "EBAY",
    "TGT",
    "BBY",
    "MU",
    "QCOM",
    "TXN",
    "AMAT",
    "SHOP",
    "TWLO",
    "ZION",
    "KSS",
    "M",
    "HAS",
    "MAT",
    "WYNN",
    "MGM",
    "EXPE",
    "CLX",
    "ULTA",
    "DPZ",
    "HOG",
    "WHR",
    "URBN",
    "AEO",
    "ANF",
    "DKS",
    "RL",
    "TPR",
    "YELP",
    "TRIP",
    "LYV",
    "NCLH",
    "RCL",
    "UAL",
    "LUV",
    "JBLU",
    "HLT",
    "MAR",
    "DRI",
    "TXRH",
    "WEN",
    "KR",
    "DG",
    "DLTR",
    "AZO",
    "ORLY",
    "WSM",
    "W",
    "CROX",
)
COLUMNS = ["open", "high", "low", "close", "volume"]


def _client():
    from alpaca.data.historical import StockHistoricalDataClient
    from dotenv import load_dotenv

    load_dotenv()
    key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env (paper keys).")
    return StockHistoricalDataClient(key, secret)


NEW_YORK = ZoneInfo("America/New_York")
# Alpaca's free plan refuses the last 15 minutes of data, so requests stop a bit before now.
RECENT_DATA_DELAY = timedelta(minutes=16)


def _bars_end(end: date | None, now: datetime | None = None) -> datetime:
    """Where a request for bars stops.

    A given end date is read as "through that day". With no end date, it's now, minus the
    delay Alpaca's free plan needs. (It used to be today's date at midnight UTC, which left out
    the day that had just closed, so the daily run planned on the day before's prices.)
    """
    if end is not None:
        return datetime.combine(end + timedelta(days=1), datetime.min.time(), tzinfo=UTC)
    return (now or datetime.now(UTC)) - RECENT_DATA_DELAY


def drop_unfinished_day(df: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Leave out today's bar while the market is still open: it isn't a full day yet."""
    ny = (now or datetime.now(UTC)).astimezone(NEW_YORK)
    if ny.hour < 16 and len(df) and df.index[-1].date() == ny.date():
        return df.iloc[:-1]
    return df


def fetch_bars(symbol: str, start: date, end: date | None = None) -> pd.DataFrame:
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Day,
        start=datetime.combine(start, datetime.min.time(), tzinfo=UTC),
        end=_bars_end(end),
        feed=DataFeed.IEX,
    )
    df = _client().get_stock_bars(request).df
    if df.empty:
        raise RuntimeError(f"no bars returned for {symbol}")
    df = df.reset_index()
    df.index = pd.DatetimeIndex(pd.to_datetime(df["timestamp"]).dt.tz_convert(None).dt.normalize())
    df.index.name = "date"
    return drop_unfinished_day(df[COLUMNS].astype(float))


def load_bars(
    symbols=DEFAULT_SYMBOLS,
    start: date = date(2018, 1, 1),
    end: date | None = None,
    cache_dir: str | Path = "data/bars",
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Return {symbol: bars}, reading from the cache when it exists.

    With no end date, bars run through the last finished trading day.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for symbol in symbols:
        path = cache / f"{symbol}.csv"
        if path.exists() and not refresh:
            df = pd.read_csv(path, index_col="date", parse_dates=True)
        else:
            df = fetch_bars(symbol, start, end)
            df.to_csv(path)
        out[symbol] = df[COLUMNS]
    return out


def synthetic_bars(n: int = 900, seed: int = 0, drift: float = 0.0004) -> pd.DataFrame:
    """Random-walk bars for tests and dry runs. No network needed."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(drift, 0.015, n)
    close = 100 * np.exp(np.cumsum(returns))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    index = pd.bdate_range("2020-01-01", periods=n, name="date")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=index
    )


def synthetic_universe(symbols=("AAA", "BBB", "CCC", "SPY"), n: int = 900):
    return {s: synthetic_bars(n=n, seed=i) for i, s in enumerate(symbols)}
