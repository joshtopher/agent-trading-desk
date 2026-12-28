import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mkt = bars["mkt_close"]
    mret = mkt.pct_change()

    # Part of each day's move that the market does not explain
    beta = ret.rolling(120, min_periods=60).cov(mret) / mret.rolling(120, min_periods=60).var()
    beta = beta.clip(0.0, 3.0)
    resid = ret - beta.shift(1) * mret

    # 5-day residual move, measured against the noise level BEFORE those 5 days
    noise = resid.rolling(60, min_periods=40).std().shift(5)
    z = resid.rolling(5).sum() / (noise.replace(0.0, np.nan) * np.sqrt(5.0))

    # Long-term uptrend, and not one of the weakest stocks over six months
    sma200 = close.rolling(200, min_periods=120).mean()
    trend = (close > sma200) & ~(bars["xs_rank_126"] < 0.3)

    # Attention spike in the last 5 days suggests real news: stand aside
    quiet = pd.Series(True, index=bars.index)
    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"].astype(float)
        usual = views.rolling(60, min_periods=30).median().shift(5)
        spike = views.rolling(5, min_periods=1).max() / usual.replace(0.0, np.nan)
        quiet = ~(spike > 2.5)

    # Broad market not in a deep slide: half size below its 200-day average
    mkt_ok = mkt >= mkt.rolling(200, min_periods=120).mean()
    regime = pd.Series(np.where(mkt_ok, 1.0, 0.5), index=bars.index)

    vol = ret.rolling(20, min_periods=20).std()
    size = (0.022 / vol.replace(0.0, np.nan)).clip(upper=1.0).fillna(0.0) * regime

    entry = ((z < -1.4) & trend & quiet).to_numpy()
    rebound = (close > close.rolling(5).mean()).to_numpy()
    size_arr = size.to_numpy()

    out = np.zeros(len(bars))
    pos = 0.0
    held = 0
    for i in range(len(bars)):
        if pos > 0.0:
            held += 1
            if rebound[i] or held >= 10:
                pos = 0.0
        elif entry[i]:
            pos = size_arr[i]
            held = 0
        out[i] = pos

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
