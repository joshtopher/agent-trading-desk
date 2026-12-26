import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    nan = pd.Series(np.nan, index=bars.index)

    # Attention: two-week average of log views against its own past-year median.
    views = bars["sig_wiki_views"] if "sig_wiki_views" in bars.columns else nan
    logv = np.log1p(views.astype(float).clip(lower=0))
    recent = logv.rolling(10, min_periods=7).mean()
    normal = logv.rolling(252, min_periods=90).median()
    excess = recent - normal  # > 0 means more attention than usual

    # Sharp one-off spike in attention
    spike = (logv - normal).rolling(5, min_periods=1).max()

    # Trend of the stock and of the market
    trend_ma = close.rolling(150, min_periods=100).mean()
    mkt = bars["mkt_close"]
    mkt_ma = mkt.rolling(200, min_periods=120).mean()

    n = len(bars)
    c = close.to_numpy(dtype=float)
    ma = trend_ma.to_numpy(dtype=float)
    ex = excess.to_numpy(dtype=float)
    sp = spike.to_numpy(dtype=float)

    held = np.zeros(n)
    on = False
    for i in range(n):
        if np.isnan(ma[i]) or np.isnan(ex[i]):
            on = False
        elif on:
            # wide exit bands to keep turnover low
            if c[i] < 0.97 * ma[i] or ex[i] > 0.30 or sp[i] > 1.10:
                on = False
        else:
            if c[i] > 1.01 * ma[i] and ex[i] < 0.02 and sp[i] < 0.60:
                on = True
        held[i] = 1.0 if on else 0.0

    # Risk budget: smaller positions in volatile names
    vol = close.pct_change().rolling(42, min_periods=30).std() * np.sqrt(252)
    size = (0.22 / vol).clip(upper=1.0)
    size = (size * 5).round() / 5  # coarse steps avoid daily resizing

    # Market regime: full size in an uptrend, a quarter otherwise
    regime = pd.Series(np.where(mkt > mkt_ma, 1.0, 0.25), index=bars.index)

    # House disclosures: modest tilt
    zero = pd.Series(0.0, index=bars.index)
    buys = bars["sig_congress_buys_30d"] if "sig_congress_buys_30d" in bars.columns else zero
    sells = bars["sig_congress_sells_30d"] if "sig_congress_sells_30d" in bars.columns else zero
    net = buys.astype(float).fillna(0.0) - sells.astype(float).fillna(0.0)
    tilt = pd.Series(0.85, index=bars.index)
    tilt[net > 0] = 1.0
    tilt[net <= -3] = 0.6

    signal = pd.Series(held, index=bars.index) * size * regime * tilt
    return signal.fillna(0.0).clip(0.0, 1.0)
