import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()
    mret = mkt.pct_change()

    # Firm-specific return (raw return for the market fund itself).
    beta = (ret.rolling(252, min_periods=126).cov(mret)
            / mret.rolling(252, min_periods=126).var()).clip(0.0, 3.0)
    resid = ret - beta * mret
    is_market = bool(np.allclose(close.values, mkt.values, rtol=1e-6))
    if is_market:
        resid = ret

    # Scale by past volatility only, and cap outliers.
    sd = resid.rolling(63, min_periods=42).std().shift(1)
    z = (resid / sd.replace(0.0, np.nan)).clip(-4.0, 4.0)

    # Unusual volume against the stock's own recent norm.
    vol = bars["volume"].astype(float).replace(0.0, np.nan)
    norm = vol.rolling(63, min_periods=42).median().shift(1)
    abnormal = np.log(vol / norm).clip(-1.5, 2.0)

    x1 = z
    x2 = z * abnormal

    # Rolling two-variable regression of today's move on yesterday's terms.
    # Every pair used on day t ends on or before day t.
    y = z
    l1 = x1.shift(1)
    l2 = x2.shift(1)
    win, least = 504, 252
    v11 = l1.rolling(win, min_periods=least).var()
    v22 = l2.rolling(win, min_periods=least).var()
    v12 = l1.rolling(win, min_periods=least).cov(l2)
    c1y = l1.rolling(win, min_periods=least).cov(y)
    c2y = l2.rolling(win, min_periods=least).cov(y)

    # A small ridge term keeps the two coefficients stable.
    a11 = v11 * 1.1
    a22 = v22 * 1.1
    det = (a11 * a22 - v12 * v12).replace(0.0, np.nan)
    b1 = (a22 * c1y - v12 * c2y) / det
    b2 = (a11 * c2y - v12 * c1y) / det

    # Apply the stock's own response to its latest moves. The volume term
    # leads; the plain reversal term is given less weight to limit turnover.
    forecast = 0.3 * b1 * x1 + b2 * x2
    # Lasting trait: does volume usually make this stock's moves continue?
    recent = z.rolling(21, min_periods=15).sum() / np.sqrt(21.0)
    slow = b2 * recent

    fast_score = forecast.ewm(span=8, min_periods=1).mean()
    slow_score = slow.ewm(span=10, min_periods=1).mean()
    score = (fast_score / 0.03 + slow_score / 0.05).fillna(0.0)
    tilt = np.tanh(score)

    # Market stress: trend and volatility of the whole market.
    trend_weak = (mkt < mkt.rolling(200, min_periods=100).mean()).astype(float)
    mvol_fast = mret.rolling(21, min_periods=15).std()
    mvol_slow = mret.rolling(252, min_periods=126).std()
    stress = ((mvol_fast / mvol_slow) - 1.1).clip(0.0, 0.8).fillna(0.0)
    scale = (1.0 - 0.25 * trend_weak) * (1.0 - 0.4 * stress)

    target = ((0.68 + 0.32 * tilt) * scale).clip(0.0, 1.0).fillna(0.0)

    # Trade only when the target moves far enough from the held position.
    out = np.zeros(len(target))
    held = 0.0
    for i, t in enumerate(target.values):
        if abs(t - held) >= 0.15:
            held = round(float(t) * 10.0) / 10.0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
