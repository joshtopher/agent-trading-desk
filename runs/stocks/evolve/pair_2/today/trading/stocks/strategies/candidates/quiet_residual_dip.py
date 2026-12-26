import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    ret = close.pct_change()
    mret = mkt.pct_change()

    # Stock-specific move: remove the part explained by the market
    beta = ret.rolling(120, min_periods=60).cov(mret) / mret.rolling(120, min_periods=60).var()
    resid = ret - beta * mret
    resid_vol = resid.rolling(60, min_periods=40).std()
    z = resid.rolling(5).sum() / (resid_vol * np.sqrt(5)).replace(0, np.nan)

    # Long-term uptrend in the stock
    sma200 = close.rolling(200, min_periods=150).mean()
    uptrend = close > sma200

    # Do not buy while the whole market is in free fall
    calm_market = mkt.pct_change(5) > -0.05

    # "Quiet" dip: no surge in public attention during the drop
    quiet = pd.Series(True, index=bars.index)
    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"]
        usual = views.rolling(60, min_periods=20).median()
        surge = views.rolling(5, min_periods=1).max() / usual.replace(0, np.nan)
        quiet = ~(surge > 2.0)  # missing data counts as quiet

    entry = (uptrend & calm_market & quiet & (z < -1.2)).to_numpy()
    bounce = (close > close.rolling(5).mean()).to_numpy()

    # Size down volatile names so no single stock dominates risk
    vol = ret.rolling(20, min_periods=15).std()
    size = (0.022 / vol.replace(0, np.nan)).clip(0.3, 1.0).fillna(0.0).to_numpy()

    pos = np.zeros(len(bars))
    held = 0
    current = 0.0
    for i in range(len(bars)):
        if current > 0:
            held += 1
            if bounce[i] or held >= 10:
                current = 0.0
        elif entry[i]:
            current = size[i]
            held = 0
        pos[i] = current

    return pd.Series(pos, index=bars.index)
