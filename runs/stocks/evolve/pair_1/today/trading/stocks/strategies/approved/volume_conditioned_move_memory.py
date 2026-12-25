import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: stay invested at all times (no entry window). The tilt comes from
    # how THIS stock has behaved after moves made on high or low volume.
    close = bars["close"]
    ret = close.pct_change()
    mkt_ret = bars["mkt_close"].pct_change()
    excess = ret - mkt_ret

    log_vol = np.log(bars["volume"].where(bars["volume"] > 0))
    abnormal = log_vol - log_vol.rolling(126, min_periods=63).mean()

    horizon = 5
    move = excess.rolling(horizon).sum()
    heat = abnormal.rolling(horizon, min_periods=3).mean().clip(-1.5, 1.5)
    cross = move * heat

    # Training pairs: predictors from `horizon` days ago, outcome realised by today.
    data = pd.DataFrame({
        "x1": move.shift(horizon),
        "x2": cross.shift(horizon),
        "y": move,
    }).replace([np.inf, -np.inf], np.nan)
    data = data.where(data.notna().all(axis=1))

    window, minimum = 756, 252
    roll1 = data["x1"].rolling(window, min_periods=minimum)
    roll2 = data["x2"].rolling(window, min_periods=minimum)
    v11 = roll1.var() * 1.2  # ridge shrinkage for stability
    v22 = roll2.var() * 1.2
    v12 = roll1.cov(data["x2"])
    c1y = roll1.cov(data["y"])
    c2y = roll2.cov(data["y"])

    det = v11 * v22 - v12 * v12
    det = det.where(det > 1e-16)
    b1 = (v22 * c1y - v12 * c2y) / det
    b2 = (v11 * c2y - v12 * c1y) / det

    forecast = b1 * move + b2 * cross
    # Scale by the typical size of an outcome, so weak relationships stay small.
    noise = move.rolling(252, min_periods=126).std()
    strength = forecast / noise.where(noise > 1e-8)
    strength = strength.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    tilt = 1.0 + 0.7 * np.tanh(strength.ewm(span=4, adjust=False).mean() / 0.12)

    # Volatility-scaled core keeps drawdowns contained.
    daily_vol = ret.rolling(42, min_periods=21).std()
    core = (0.0065 / daily_vol.where(daily_vol > 1e-6)).clip(upper=0.6)

    mkt_vol = mkt_ret.rolling(21, min_periods=10).std()
    mkt_usual = mkt_ret.rolling(252, min_periods=63).std()
    calm = (mkt_usual / mkt_vol.where(mkt_vol > 1e-6)).clip(0.5, 1.0).fillna(1.0)

    target = (core * tilt * calm).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to avoid paying costs on tiny adjustments.
    out = np.zeros(len(target))
    held = 0.0
    for i, want in enumerate(target.to_numpy()):
        if abs(want - held) > 0.07 or (want == 0.0 and held != 0.0):
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index)
