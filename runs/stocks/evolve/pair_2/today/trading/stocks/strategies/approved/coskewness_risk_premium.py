import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    r = close.pct_change()
    m = mkt.pct_change()

    win, minp = 252, 126

    # Market-model residual, using only trailing data
    beta = r.rolling(win, min_periods=minp).cov(m) / m.rolling(win, min_periods=minp).var()
    alpha = (r.rolling(win, min_periods=minp).mean()
             - beta * m.rolling(win, min_periods=minp).mean())
    resid = r - alpha - beta * m

    # Standardised coskewness: does the stock's own surprise turn negative
    # on the days when the market moves a lot, in either direction?
    m_dev = m - m.rolling(win, min_periods=minp).mean()
    # Clip extreme residuals so one earnings day cannot set the whole estimate
    scale = resid.rolling(63, min_periods=42).std().shift(1)
    clipped = resid.clip(lower=-4 * scale, upper=4 * scale)
    num = (clipped * m_dev ** 2).rolling(win, min_periods=minp).mean()
    res_std = clipped.rolling(win, min_periods=minp).std()
    den = res_std * m.rolling(win, min_periods=minp).var()
    coskew = num / den.where((den > 0) & (res_std > 1e-6))

    # Negative coskewness -> positive score; unknown (or SPY) -> neutral
    score = (-coskew / 0.3).clip(-1.0, 1.0)
    score = score.rolling(10, min_periods=1).mean().fillna(0.0)

    # Size by the stock's own risk so no single name dominates
    stock_vol = r.rolling(63, min_periods=20).std()
    size = (0.018 / stock_vol).clip(0.35, 1.0)

    # Trim when the market is rough or below its long average
    mkt_vol = m.rolling(21, min_periods=10).std()
    calm = (0.010 / mkt_vol).clip(0.35, 1.0)
    long_avg = mkt.rolling(200, min_periods=60).mean()
    trend = pd.Series(np.where(mkt < long_avg, 0.6, 1.0), index=bars.index)

    position = (0.65 + 0.35 * score) * size * calm * trend

    # Coarse steps keep turnover and costs down
    position = (position * 10).round() / 10
    return position.fillna(0.0).clip(0.0, 1.0)
