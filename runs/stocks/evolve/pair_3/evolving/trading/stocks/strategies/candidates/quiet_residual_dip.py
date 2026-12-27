import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mkt = bars["mkt_close"]
    mret = mkt.pct_change()

    # Stock-specific move: remove the market part using a trailing beta
    beta = ret.rolling(120, min_periods=60).cov(mret) / mret.rolling(120, min_periods=60).var()
    beta = beta.clip(0.0, 2.5).fillna(1.0)
    resid = ret - beta * mret
    resid_vol = resid.rolling(60, min_periods=40).std()
    z = resid.rolling(3).sum() / (resid_vol * np.sqrt(3.0))
    # SPY has no residual against itself, so use its own move instead
    if np.nanmax(np.abs(resid.values[1:])) < 1e-8 if len(resid) > 1 else False:
        z = ret.rolling(3).sum() / (ret.rolling(60, min_periods=40).std() * np.sqrt(3.0))

    # Long-term uptrend
    trend = close > close.rolling(200, min_periods=120).mean()

    # Quiet dip: no burst of public attention during the drop
    quiet = pd.Series(True, index=bars.index)
    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"].astype(float)
        base = views.rolling(60, min_periods=20).median()
        spike = views.rolling(3, min_periods=1).max() / base.replace(0.0, np.nan)
        quiet = ~(spike > 1.6)

    entry = ((z < -1.1) & trend & quiet).values
    bounced = (close > close.rolling(5).mean()).values

    # Smaller positions in very volatile names
    vol = ret.rolling(20, min_periods=15).std()
    size = (0.022 / vol).clip(0.3, 1.0).fillna(0.3).values

    out = np.zeros(len(bars))
    held = 0
    pos = 0.0
    for i in range(len(bars)):
        if pos > 0:
            held += 1
            if bounced[i] or held >= 8:
                pos = 0.0
        elif entry[i]:
            pos = size[i]
            held = 0
        out[i] = pos

    return pd.Series(out, index=bars.index)
