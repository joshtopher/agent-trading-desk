import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Volatility measured before the dip, so the drop does not inflate its own yardstick
    vol = ret.rolling(60, min_periods=40).std().shift(3)
    z3 = (close / close.shift(3) - 1.0) / (vol * np.sqrt(3.0))

    sma5 = close.rolling(5).mean()
    sma200 = close.rolling(200, min_periods=150).mean()
    mkt = bars["mkt_close"]
    mkt_up = mkt > mkt.rolling(200, min_periods=150).mean()

    uptrend = (close > sma200) | (bars["xs_rank_126"] > 0.7)

    # A surge in article views suggests real news behind the fall; missing data passes
    quiet = pd.Series(True, index=bars.index)
    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"].astype(float)
        usual = views.rolling(60, min_periods=20).median()
        surge = views.rolling(3, min_periods=1).max() / usual
        quiet = ~(surge > 2.5)

    entry = (z3 < -1.2) & uptrend & mkt_up & quiet
    recovered = close > sma5

    # Smaller positions in more volatile names
    size = (0.02 / vol).clip(lower=0.35, upper=1.0).fillna(0.0)

    entry_arr = entry.to_numpy()
    exit_arr = recovered.to_numpy()
    size_arr = size.to_numpy()
    out = np.zeros(len(bars))

    held = 0.0
    days = 0
    for i in range(len(bars)):
        if held > 0:
            days += 1
            if exit_arr[i] or days >= 10:
                held = 0.0
        elif entry_arr[i]:
            held = size_arr[i]
            days = 0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
