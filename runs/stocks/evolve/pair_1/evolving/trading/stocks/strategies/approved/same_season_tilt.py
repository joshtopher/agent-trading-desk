import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float)

    # Daily return of the stock beyond the market's.
    excess = np.log(close / close.shift(1)) - np.log(mkt / mkt.shift(1))
    month_excess = excess.rolling(21, min_periods=21).sum()

    # The 21 days that FOLLOWED this point of the year, 1 to 5 years ago.
    # A shift of 252*k - 21 ends the window 252*k - 21 days in the past.
    past = pd.concat(
        [month_excess.shift(252 * k - 21) for k in range(1, 6)], axis=1
    )
    years = past.count(axis=1)
    seasonal = past.mean(axis=1)

    # Express in units of the stock's own monthly noise, and trust it less
    # when only a few years of history are available.
    noise = excess.rolling(252, min_periods=60).std() * np.sqrt(21)
    score = seasonal / noise.replace(0.0, np.nan)
    score = (score * years / (years + 2.0)).fillna(0.0).clip(-1.0, 1.0)

    # Weekly-scale smoothing and coarse steps keep turnover low.
    tilt = (0.65 + 0.8 * score).clip(0.2, 1.0)
    tilt = tilt.rolling(5, min_periods=1).mean()
    tilt = (tilt * 5.0).round() / 5.0

    # Market brake: smaller when SPY is volatile or below its long average.
    mkt_ret = mkt.pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=10).std() * np.sqrt(252)
    vol_scale = (0.16 / mkt_vol.replace(0.0, np.nan)).clip(0.35, 1.0)
    vol_scale = ((vol_scale.fillna(0.7) * 5.0).round() / 5.0)

    long_avg = mkt.rolling(200, min_periods=100).mean()
    trend_scale = pd.Series(1.0, index=bars.index)
    trend_scale[mkt < long_avg] = 0.6

    signal = tilt * vol_scale * trend_scale
    return signal.fillna(0.0).clip(0.0, 1.0)
