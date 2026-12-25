import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    vol = ret.rolling(60, min_periods=40).std()

    # Size of the last 5 days' move relative to the stock's own normal noise
    dip_score = (close / close.shift(5) - 1.0) / (vol * np.sqrt(5.0))

    trend = close > close.rolling(200, min_periods=120).mean()
    exit_mean = close.rolling(5).mean()

    mkt = bars["mkt_close"]
    mkt_up = mkt > mkt.rolling(200, min_periods=120).mean()

    # Attention spike: any of the last 5 days far above the usual page views.
    # Missing data counts as "no spike".
    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"].astype(float)
        usual = views.rolling(60, min_periods=20).median()
        spike = (views / usual.where(usual > 0)).rolling(5, min_periods=1).max()
        quiet = ~(spike > 1.8)
    else:
        quiet = pd.Series(True, index=bars.index)

    entry = (dip_score < -1.0) & trend & quiet

    # Smaller positions for volatile stocks, and half size in a weak market
    size = (0.018 / vol).clip(upper=1.0).fillna(0.0)
    size = size.where(mkt_up, size * 0.5)

    entry_v = entry.to_numpy()
    size_v = size.to_numpy()
    close_v = close.to_numpy()
    mean_v = exit_mean.to_numpy()

    out = np.zeros(len(bars))
    position = 0.0
    held = 0
    for i in range(len(bars)):
        if position > 0.0:
            held += 1
            if close_v[i] > mean_v[i] or held >= 10:
                position = 0.0
        elif entry_v[i]:
            position = size_v[i]
            held = 0
        out[i] = position

    return pd.Series(out, index=bars.index)
