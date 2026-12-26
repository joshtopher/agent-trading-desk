import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold stocks without outsized downside market capture, sized by volatility."""
    window = 126        # about six months
    enter_below = 1.2   # downside capture needed to buy
    exit_above = 1.5    # downside capture that forces a sale
    target_vol = 0.015  # daily volatility that earns a full position
    resize_step = 0.2   # smallest size change worth trading

    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Downside capture, using past data only
    down_days = mkt < 0
    min_obs = window // 4
    stock_down = ret.where(down_days).rolling(window, min_periods=min_obs).mean()
    mkt_down = mkt.where(down_days).rolling(window, min_periods=min_obs).mean()
    down_cap = stock_down / mkt_down.replace(0.0, np.nan)

    vol = ret.rolling(window, min_periods=min_obs).std()
    size = (target_vol / vol.replace(0.0, np.nan)).clip(upper=1.0)

    down_v = down_cap.to_numpy()
    size_v = size.to_numpy()

    out = np.zeros(len(bars))
    held = False
    pos = 0.0
    for i in range(len(bars)):
        d, s = down_v[i], size_v[i]
        if np.isnan(d) or np.isnan(s):
            held, pos = False, 0.0
            continue

        # Band between entry and exit keeps turnover low
        if not held and d < enter_below:
            held = True
            pos = s
        elif held and d > exit_above:
            held = False
            pos = 0.0
        elif held and abs(s - pos) > resize_step:
            pos = s

        out[i] = pos

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
