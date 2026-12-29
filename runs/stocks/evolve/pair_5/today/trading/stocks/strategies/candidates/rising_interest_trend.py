import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    flat = pd.Series(0.0, index=bars.index)
    if "sig_wiki_views" not in bars.columns:
        return flat

    close = bars["close"]
    # Log views, so one-day news spikes do not dominate. Medians add more robustness.
    views = np.log1p(bars["sig_wiki_views"].astype(float).clip(lower=0))
    month = views.rolling(21, min_periods=15).median()
    quarter = views.rolling(63, min_periods=45).median()
    year = views.rolling(252, min_periods=126).median()

    # Interest is building at two speeds; each one counts for half.
    interest = 0.5 * (month > year).astype(float) + 0.5 * (quarter > year).astype(float)

    # Attention has no direction, so price must supply it.
    rising = (close > close.rolling(100).mean()) & (close > close.shift(63))

    # Steadier position size: scale down names with high recent volatility.
    vol = close.pct_change().rolling(42).std() * np.sqrt(252)
    size = (0.25 / vol).clip(upper=1.0)

    # Half size when the market is below its long-run average.
    mkt = bars["mkt_close"]
    market = pd.Series(np.where(mkt > mkt.rolling(200).mean(), 1.0, 0.5), index=bars.index)

    target = interest * rising.astype(float) * size * market
    # Scale in and out over two weeks, in steps of 0.1, to limit turnover.
    target = target.fillna(0.0).rolling(10, min_periods=1).mean()
    target = (target * 10).round() / 10
    return target.fillna(0.0).clip(0.0, 1.0)
