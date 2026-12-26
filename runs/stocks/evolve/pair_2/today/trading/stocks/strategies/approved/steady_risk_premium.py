import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: uncertainty about risk itself (volatility of volatility) is poorly
    # rewarded. No entry pattern, price trend or momentum is assumed; the book
    # stays broadly invested so that it does not depend on rare events.
    close = bars["close"]
    ret = close.pct_change()

    # How much the stock's monthly volatility has moved around over six months,
    # relative to its average level.
    vol_21 = ret.rolling(21, min_periods=15).std()
    vol_mean = vol_21.rolling(126, min_periods=63).mean()
    vol_of_vol = vol_21.rolling(126, min_periods=63).std() / vol_mean.replace(0, np.nan)

    # Compare with the stock's own past two years (trailing window only).
    unsteady_rank = vol_of_vol.rolling(504, min_periods=126).rank(pct=True)
    steadiness = (1.0 - unsteady_rank).fillna(0.5)
    tilt = 0.25 + 0.75 * steadiness

    # Fixed risk budget per stock.
    vol_63 = ret.rolling(63, min_periods=20).std()
    stock_size = (0.016 / vol_63.replace(0, np.nan)).clip(upper=1.0)

    # Cut everything when market volatility is above its usual level.
    mkt_ret = bars["mkt_close"].pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=15).std()
    mkt_usual = mkt_vol.rolling(504, min_periods=126).median()
    mkt_scale = ((mkt_usual / mkt_vol.replace(0, np.nan)) ** 1.5).clip(lower=0.2, upper=1.0)
    mkt_scale = mkt_scale.fillna(0.7)

    target = (tilt * stock_size * mkt_scale).fillna(0.0)

    # Smooth and move in coarse steps to keep trading costs low.
    smooth = target.rolling(5, min_periods=1).mean()
    position = (smooth * 5.0).round() / 5.0
    return position.clip(lower=0.0, upper=1.0)
