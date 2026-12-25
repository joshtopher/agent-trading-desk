import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    prev = close.shift(1)

    # True range as a fraction of price, so splits and price level do not matter.
    true_range = pd.concat(
        [
            bars["high"] - bars["low"],
            (bars["high"] - prev).abs(),
            (bars["low"] - prev).abs(),
        ],
        axis=1,
    ).max(axis=1) / close

    # Stock compression: recent range versus its own quarterly norm.
    range_ratio = true_range.rolling(10).mean() / true_range.rolling(63).mean()
    stock_calm = ((1.15 - range_ratio) / 0.30).clip(0.0, 1.0)

    # Market calm: SPY's 20-day volatility versus its trailing one-year median.
    mkt_vol = bars["mkt_close"].pct_change().rolling(20).std()
    mkt_norm = mkt_vol.rolling(252, min_periods=126).median()
    mkt_calm = ((1.40 - mkt_vol / mkt_norm) / 0.50).clip(0.0, 1.0)

    # Inverse-volatility size.
    stock_vol = close.pct_change().rolling(42).std() * np.sqrt(252)
    size = (0.25 / stock_vol).clip(upper=1.0)

    # Soft long-trend gate.
    trend = pd.Series(
        np.where(close > close.rolling(150, min_periods=100).mean(), 1.0, 0.2),
        index=bars.index,
    )

    raw = size * trend * (0.4 * stock_calm + 0.6 * mkt_calm)

    # Smooth, then use coarse steps to limit turnover and costs.
    smooth = raw.ewm(span=5, adjust=False).mean()
    position = (smooth * 4).round() / 4

    return position.fillna(0.0).clip(0.0, 1.0)
