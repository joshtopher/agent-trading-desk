import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # The last rejected ideas relied on short timing windows and sat mostly flat.
    # This one stays invested and only changes how much is held, slowly.
    close = bars["close"].astype(float)
    ret = close.pct_change()

    # Yearly volatility and recent volatility (annualised).
    long_vol = ret.rolling(252, min_periods=63).std() * np.sqrt(252)
    short_vol = ret.rolling(42, min_periods=21).std() * np.sqrt(252)

    # Distance below the 52-week closing high, in units of the stock's own
    # yearly volatility, so jumpy and dull names are judged alike.
    high = close.rolling(252, min_periods=63).max()
    distance = np.log(high / close) / long_vol.clip(lower=0.10)

    # Full weight near the high, fading to a small stub far below it.
    closeness = (1.15 - distance).clip(lower=0.15, upper=1.0)

    # Volatility-scaled size limits drawdowns from the riskiest names.
    size = (0.22 / short_vol.clip(lower=0.08)).clip(upper=1.0)

    # The anchor is less informative when the whole market is far off its own high.
    mkt = bars["mkt_close"].astype(float)
    mkt_high = mkt.rolling(252, min_periods=63).max()
    mkt_gap = 1.0 - mkt / mkt_high
    market = (1.0 - (mkt_gap - 0.05).clip(lower=0.0) * 3.0).clip(lower=0.4, upper=1.0)

    target = (closeness * size * market).rolling(5, min_periods=1).mean()

    # Coarse steps keep turnover and costs low.
    target = (target * 8.0).round() / 8.0
    return target.fillna(0.0).clip(0.0, 1.0)
