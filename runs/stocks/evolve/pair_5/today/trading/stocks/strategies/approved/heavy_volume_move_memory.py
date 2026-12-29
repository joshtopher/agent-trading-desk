import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Learn whether a stock's heavy-volume moves against SPY continue or reverse.

    Dropped premise: that some 'calm' or 'healthy' state tells us when owning is safe.
    Risk is limited by a steady partial position; the tilt is stock-specific.
    """
    base, swing = 0.55, 0.35
    horizon = 5

    close = bars["close"].astype(float)
    market = bars["mkt_close"].astype(float)
    volume = bars["volume"].astype(float)

    excess = np.log(close).diff() - np.log(market).diff()
    scale = excess.rolling(63, min_periods=40).std()
    # SPY has no move against itself: leave it at the core position
    scale = scale.where(scale > 1e-6)
    move = (excess / scale).clip(-3.0, 3.0)

    usual = volume.rolling(60, min_periods=40).median()
    heavy = np.log(volume.where(volume > 0) / usual.where(usual > 0)).clip(-1.5, 1.5)
    loaded = move * heavy

    # outcome of the week that FOLLOWED day t-horizon, fully known at day t
    outcome = move.rolling(horizon).sum()
    x1 = move.rolling(horizon).mean()
    x2 = loaded.rolling(horizon).mean()
    p1 = x1.shift(horizon)
    p2 = x2.shift(horizon)

    valid = outcome.notna() & p1.notna() & p2.notna()
    y = outcome.where(valid)
    a = p1.where(valid)
    b = p2.where(valid)

    def cov(u, w):
        window, least = 504, 252
        return ((u * w).rolling(window, min_periods=least).mean()
                - u.rolling(window, min_periods=least).mean()
                * w.rolling(window, min_periods=least).mean())

    v11 = cov(a, a)
    v22 = cov(b, b)
    v12 = cov(a, b)
    c1y = cov(a, y)
    c2y = cov(b, y)

    # ridge shrinkage keeps the two slopes stable when the inputs overlap
    r11 = v11 * 1.2
    r22 = v22 * 1.2
    det = r11 * r22 - v12 * v12
    det = det.where(det > 1e-10)
    slope1 = (r22 * c1y - v12 * c2y) / det
    slope2 = (r11 * c2y - v12 * c1y) / det

    forecast = slope1 * x1 + slope2 * x2
    typical = np.sqrt((forecast ** 2).rolling(252, min_periods=60).mean())
    strength = forecast / typical.where(typical > 1e-9)

    target = base + swing * np.tanh(strength)
    target = target.fillna(base)
    target = target.rolling(horizon, min_periods=1).mean()
    target = (target * 10).round() / 10

    return target.clip(0.0, 1.0)
