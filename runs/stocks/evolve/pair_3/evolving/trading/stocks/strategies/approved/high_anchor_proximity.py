import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Shared flaw of recent rejects: that selective, short-lived entries earn enough
    # after costs. Here every name is always held; only the size changes, and slowly.
    close = bars["close"]
    ret = close.pct_change()

    # Distance below the 52-week closing high, in units of one quarter's typical move,
    # so volatile and quiet stocks are judged on the same scale.
    high = close.rolling(252, min_periods=60).max()
    vol = ret.rolling(126, min_periods=40).std()
    gap = (1.0 - close / high) / (vol * np.sqrt(63))
    gap = gap.replace([np.inf, -np.inf], np.nan).rolling(5, min_periods=1).mean()

    # Wide entry and exit bands keep turnover low.
    state = 1  # 0 = far below the high, 1 = middle, 2 = pressing the high
    states = []
    for g in gap.to_numpy():
        if not np.isnan(g):
            if g < 0.35:
                state = 2
            elif g > 2.2:
                state = 0
            elif state == 2 and g > 1.0:
                state = 1
            elif state == 0 and g < 1.4:
                state = 1
        states.append(state)

    size = pd.Series(states, index=bars.index).map({0: 0.25, 1: 0.55, 2: 1.0}).astype(float)

    # The same anchor for the market: trim while SPY is well off its own yearly high.
    mkt = bars["mkt_close"]
    mkt_off = 1.0 - mkt / mkt.rolling(252, min_periods=60).max()
    weak = False
    scale = []
    for d in mkt_off.to_numpy():
        if d > 0.10:
            weak = True
        elif d < 0.06:
            weak = False
        scale.append(0.6 if weak else 1.0)

    # Mild cap on very volatile names, in coarse steps to avoid daily resizing.
    annual_vol = vol * np.sqrt(252)
    vol_scale = pd.Series(1.0, index=bars.index)
    vol_scale[annual_vol > 0.40] = 0.75
    vol_scale[annual_vol > 0.60] = 0.5

    signal = size * pd.Series(scale, index=bars.index) * vol_scale
    return signal.fillna(0.0).clip(0.0, 1.0)
