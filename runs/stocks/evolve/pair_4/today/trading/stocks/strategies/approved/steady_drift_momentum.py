import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Six-month trend, skipping the last two weeks to avoid short-term reversal.
    skip, span = 10, 126
    mom = close.shift(skip) / close.shift(skip + span) - 1.0

    # Share of up days minus share of down days: how gradually the move was built.
    sign = np.sign(ret)
    breadth = sign.shift(skip).rolling(span).mean()

    target = pd.Series(0.55, index=bars.index)  # neutral, including warm-up
    rising = mom > 0
    falling = mom <= 0
    target[rising & (breadth > 0.04)] = 1.0    # steady riser
    target[rising & (breadth <= 0.04)] = 0.55  # riser driven by a few jumps
    target[falling & (breadth >= 0)] = 0.45    # fall driven by a few jumps
    target[falling & (breadth < 0)] = 0.15     # steady faller

    # Smooth threshold flicker.
    target = target.rolling(10, min_periods=1).mean()

    # Keep each stock's risk contribution moderate.
    vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252)
    vol_scale = (0.28 / vol).clip(lower=0.35, upper=1.0).fillna(0.6)

    # Trend signals are less reliable when the market is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    weak = (mkt < mkt_avg).astype(float).rolling(5, min_periods=1).mean()
    mkt_scale = 1.0 - 0.45 * weak

    raw = (target * vol_scale * mkt_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band: move only when the target has shifted enough.
    values = raw.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, x in enumerate(values):
        if abs(x - held) >= 0.15:
            held = x
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
