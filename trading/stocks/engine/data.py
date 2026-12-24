"""Daily prices from Alpaca, saved to disk as CSV.

Past prices are adjusted for stock splits, spin-offs and dividends. In a 10-for-1 split each share
is worth a tenth as much and owners have 10 times as many, so nobody loses money; raw prices
would show it as a 90% crash. Adjusting only changes older prices: the newest one is the real one.
Orders are still sized from raw prices (see real_prices).
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from trading.core.alpaca_paper import require_keys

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

    return StockHistoricalDataClient(*require_keys("stocks"))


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
    if ny.hour < 16:
        return df[df.index < pd.Timestamp(ny.date())]
    return df


def _request_bars(symbols, start: datetime, end: datetime, adjustment: str) -> pd.DataFrame:
    """Daily bars from all US exchanges. The free plan allows it for prices over 15 minutes old,
    and they go back to 2016."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    request = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
        adjustment=Adjustment(adjustment),
        feed=DataFeed.SIP,
    )
    return _client().get_stock_bars(request).df


def _by_date(df: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    df = df.reset_index()
    df.index = pd.DatetimeIndex(pd.to_datetime(df["timestamp"]).dt.tz_convert(None).dt.normalize())
    df.index.name = "date"
    return drop_unfinished_day(df, now)


def fetch_bars(symbol: str, start: date, end: date | None = None) -> pd.DataFrame:
    first = datetime.combine(start, datetime.min.time(), tzinfo=UTC)
    df = _request_bars(symbol, first, _bars_end(end), "all")
    if df.empty:
        raise RuntimeError(f"no bars returned for {symbol}")
    return _by_date(df)[COLUMNS].astype(float)


def real_prices(symbols, now: datetime | None = None) -> dict[str, float]:
    """{symbol: its last closing price, as it really traded}. Orders are sized from these."""
    end = _bars_end(None, now)
    df = _request_bars(list(symbols), end - timedelta(days=10), end, "raw")
    closes = _by_date(df, now).groupby("symbol")["close"].last()
    return {s: float(p) for s, p in closes.items()}


STOPPED_DAYS = 3  # trading days with no price before a stock counts as gone, not just paused


def stopped(bars: dict[str, pd.DataFrame]) -> dict[str, str]:
    """{stock: its last day with a price}, for stocks that no longer trade, such as a company that
    was bought. A strategy's last signal for one would otherwise stand forever."""
    days = sorted(set().union(*(df.index[-STOPPED_DAYS - 1 :] for df in bars.values())))
    if len(days) <= STOPPED_DAYS:
        return {}
    cutoff = days[-STOPPED_DAYS]
    return {
        s: f"{df.index[-1]:%Y-%m-%d}" for s, df in sorted(bars.items()) if df.index[-1] < cutoff
    }


def _fresh(path: Path) -> bool:
    """Whether a saved file is from today. An older one can't be reused or added to: every split
    or dividend since then changes all the prices before it."""
    if not path.exists():
        return False
    saved = datetime.fromtimestamp(path.stat().st_mtime, UTC).astimezone(NEW_YORK)
    return saved.date() == datetime.now(UTC).astimezone(NEW_YORK).date()


def load_bars(
    symbols=DEFAULT_SYMBOLS,
    start: date = date(2018, 1, 1),
    end: date | None = None,
    cache_dir: str | Path = "data/adjusted_bars",
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Return {symbol: bars}, reading files saved earlier today when they exist.

    With no end date, bars run through the last finished trading day.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for symbol in symbols:
        path = cache / f"{symbol}.csv"
        if not refresh and _fresh(path):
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
