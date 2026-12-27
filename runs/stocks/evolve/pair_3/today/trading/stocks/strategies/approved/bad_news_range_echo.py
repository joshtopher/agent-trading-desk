import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Assumption dropped: that a particular price pattern, date or market memory
    # tells us when to be in. Here we are always in, and only the size changes,
    # based on how this stock's trading range reacts to its own down days.
    close = bars["close"]
    prev = close.shift(1)
    ret = close.pct_change()

    true_high = np.maximum(bars["high"], prev)
    true_low = np.minimum(bars["low"], prev)
    rng = (true_high - true_low) / prev

    # Today's range against the normal range BEFORE yesterday, so that
    # yesterday's (triggering) day does not inflate its own baseline.
    usual = rng.shift(2).rolling(20, min_periods=15).mean()
    surprise = (rng / usual.replace(0, np.nan)).clip(upper=4.0)

    after_down = ret.shift(1) < 0
    after_up = ret.shift(1) > 0
    mean_down = surprise.where(after_down).rolling(252, min_periods=60).mean()
    mean_up = surprise.where(after_up).rolling(252, min_periods=60).mean()

    # Positive: ranges widen more after down days than after up days.
    echo = np.log(mean_down / mean_up)
    echo = echo.rolling(10, min_periods=1).mean()

    # 0.06 is roughly the ordinary asymmetry for a stock. Unknown = ordinary.
    dial = (0.62 - 3.0 * (echo.fillna(0.06) - 0.06)).clip(0.2, 1.0)

    vol = ret.rolling(60, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.28 / vol).clip(0.35, 1.0).fillna(0.5)

    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    mkt_vol = mkt.pct_change().rolling(20, min_periods=10).std() * np.sqrt(252)
    weak = (mkt < mkt_avg).astype(float)
    market_scale = (1.0 - 0.35 * weak) * (0.20 / mkt_vol).clip(0.5, 1.0).fillna(1.0)

    target = (dial * vol_scale * market_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to keep costs low.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if abs(want - held) >= 0.12:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index)
