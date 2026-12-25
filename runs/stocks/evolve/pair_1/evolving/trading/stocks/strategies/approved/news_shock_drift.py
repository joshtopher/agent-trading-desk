import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: news-driven range breaks drift. No dip, calendar or calm-entry
    # timing; the account stays invested and events only tilt the weight.
    close = bars["close"]
    ret = close.pct_change()
    mkt_ret = bars["mkt_close"].pct_change()

    # Market-adjusted return; beta and noise level use only days before today.
    beta = (ret.rolling(120, min_periods=60).cov(mkt_ret)
            / mkt_ret.rolling(120, min_periods=60).var()).shift(1)
    beta = beta.clip(0.0, 3.0).fillna(1.0)
    abnormal = ret - beta * mkt_ret
    noise = abnormal.rolling(60, min_periods=40).std().shift(1)
    z = abnormal / noise.where(noise > 0.002)

    typical_volume = bars["volume"].rolling(60, min_periods=40).median().shift(1)
    heavy = bars["volume"] / typical_volume.where(typical_volume > 0)

    good = ((z > 2.5) & (heavy > 1.8)).to_numpy()
    bad = ((z < -2.5) & (heavy > 1.8)).to_numpy()

    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    px = close.to_numpy(dtype=float)

    base_weight = 0.6
    hold_days = 63

    tilt = np.full(len(bars), base_weight)
    state = 0          # +1 good news live, -1 bad news live, 0 none
    age = 0
    event_high = 0.0
    event_low = 0.0

    for i in range(len(bars)):
        if good[i] or bad[i]:
            state = 1 if good[i] else -1
            age = 0
            event_high = high[i]
            event_low = low[i]
        elif state != 0:
            age += 1
            if age > hold_days:
                state = 0
            elif state == 1 and px[i] < event_low:
                # The good news was fully given back: treat as failed.
                state = -1
            elif state == -1 and px[i] > event_high:
                # The bad news was recovered: back to neutral.
                state = 0

        if state == 1:
            tilt[i] = 1.0
        elif state == -1:
            tilt[i] = 0.15

    # Size down volatile names so no single stock dominates the drawdown.
    vol = ret.rolling(60, min_periods=20).std() * math.sqrt(252)
    size = (0.30 / vol.where(vol > 0)).clip(upper=1.0).fillna(0.5)

    # Mild trim when the market is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    market = pd.Series(np.where(mkt < mkt_avg, 0.6, 1.0), index=bars.index)

    weight = pd.Series(tilt, index=bars.index) * size * market
    # Coarse steps keep small volatility changes from generating costs.
    weight = (weight * 5.0).round() / 5.0
    return weight.fillna(0.0).clip(0.0, 1.0)
