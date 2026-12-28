import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    r = close.pct_change().clip(-0.25, 0.25)
    m = mkt.pct_change()

    # Beta-adjusted residual, using only trailing windows
    beta = r.rolling(252, min_periods=126).cov(m) / m.rolling(252, min_periods=126).var()
    alpha = r.rolling(252, min_periods=126).mean() - beta * m.rolling(252, min_periods=126).mean()
    resid = r - alpha - beta * m

    # Standardised coskewness: does the residual rise or fall when the market moves a lot?
    dm = m - m.rolling(252, min_periods=126).mean()
    dm2 = dm ** 2
    num = (resid * dm2).rolling(252, min_periods=126).mean()
    resid_sd = np.sqrt((resid ** 2).rolling(252, min_periods=126).mean())
    den = resid_sd * dm2.rolling(252, min_periods=126).mean()
    coskew = num / den.where(den > 1e-12)
    # SPY has no residual against itself: keep it neutral
    coskew = coskew.where(resid_sd > 1e-4)
    coskew = coskew.ewm(span=21, adjust=False, ignore_na=True).mean()

    tilt = (0.6 - 1.2 * coskew).clip(0.2, 1.0).fillna(0.6)

    # Market risk throttle
    mkt_vol = m.ewm(span=20, min_periods=10, adjust=False).std() * np.sqrt(252)
    throttle = (0.14 / mkt_vol).clip(0.35, 1.0).fillna(0.6)
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    throttle = throttle.where(~weak, throttle * 0.8)

    raw = (tilt * throttle).clip(0.0, 1.0).to_numpy()

    # Wide no-trade band to keep costs low
    out = np.zeros(len(raw))
    pos = 0.0
    for i, target in enumerate(raw):
        if np.isfinite(target) and abs(target - pos) >= 0.12:
            pos = round(float(target), 2)
        out[i] = pos
    return pd.Series(out, index=bars.index)
