import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold stocks without outsized downside market capture, at full size."""
    window = 126        # about six months
    enter_below = 1.2   # downside capture needed to buy
    exit_above = 1.5    # downside capture that forces a sale

    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Downside capture, using past data only
    down_days = mkt < 0
    min_obs = window // 4
    stock_down = ret.where(down_days).rolling(window, min_periods=min_obs).mean()
    mkt_down = mkt.where(down_days).rolling(window, min_periods=min_obs).mean()
    down_cap = stock_down / mkt_down.replace(0.0, np.nan)

    down_v = down_cap.to_numpy()

    out = np.zeros(len(bars))
    held = False
    for i in range(len(bars)):
        d = down_v[i]
        if np.isnan(d):
            held = False
            continue

        # Band between entry and exit keeps turnover low
        if not held and d < enter_below:
            held = True
        elif held and d > exit_above:
            held = False

        out[i] = 1.0 if held else 0.0

    return pd.Series(out, index=bars.index)
