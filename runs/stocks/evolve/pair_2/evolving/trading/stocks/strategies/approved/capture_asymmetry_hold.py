import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold stocks with a favorable up/down market capture, sized by volatility."""
    close = bars["close"]
    ret = close.pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Up and down capture over about six months, using past data only
    window, min_obs = 126, 35
    up_days = mkt > 0
    down_days = mkt < 0
    stock_up = ret.where(up_days).rolling(window, min_periods=min_obs).mean()
    mkt_up = mkt.where(up_days).rolling(window, min_periods=min_obs).mean()
    stock_down = ret.where(down_days).rolling(window, min_periods=min_obs).mean()
    mkt_down = mkt.where(down_days).rolling(window, min_periods=min_obs).mean()

    up_cap = stock_up / mkt_up.replace(0.0, np.nan)
    down_cap = stock_down / mkt_down.replace(0.0, np.nan)

    # Smooth to avoid flipping on single days
    edge = (up_cap - down_cap).ewm(span=10, adjust=False).mean()
    down_s = down_cap.ewm(span=10, adjust=False).mean()

    vol = ret.rolling(63, min_periods=40).std()
    size = (0.016 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    edge_v = edge.to_numpy()
    down_v = down_s.to_numpy()
    size_v = size.to_numpy()

    out = np.zeros(len(bars))
    held = False
    pos = 0.0
    for i in range(len(bars)):
        e, d, s = edge_v[i], down_v[i], size_v[i]
        if np.isnan(e) or np.isnan(d) or np.isnan(s):
            held, pos = False, 0.0
            continue

        # Wide entry/exit band keeps turnover low
        if not held and e > 0.08 and d < 1.15:
            held = True
            pos = s
        elif held and (e < -0.08 or d > 1.4):
            held = False
            pos = 0.0
        elif held and abs(s - pos) > 0.2:
            pos = s

        out[i] = pos

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
