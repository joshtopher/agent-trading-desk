import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mkt = bars["mkt_close"]
    excess = ret - mkt.pct_change()

    # Stock-specific move in units of its own recent noise (trailing data only).
    noise = excess.rolling(63, min_periods=42).std()
    move = (excess / noise.where(noise > 1e-6)).clip(-3, 3)

    # How unusual the day's volume is for this stock.
    volume = bars["volume"].astype(float).where(bars["volume"] > 0)
    usual = volume.rolling(63, min_periods=42).median()
    heavy = np.log(volume / usual).clip(-1.0, 2.0)

    # Habit: does yesterday's volume-weighted move predict today's move,
    # beyond what yesterday's move alone does? Partial correlation over a year.
    y = move
    r = move.shift(1)
    x = (move * heavy).shift(1)

    def corr(a, b):
        return a.rolling(378, min_periods=126).corr(b)

    r_xy = corr(x, y)
    r_ry = corr(r, y)
    r_rx = corr(r, x)
    denom = np.sqrt(((1 - r_ry ** 2) * (1 - r_rx ** 2)).clip(lower=1e-6))
    partial = (r_xy - r_ry * r_rx) / denom
    habit = (partial / 0.07).clip(-1, 1)

    # Latest push: recent moves that came on above-normal volume.
    push_raw = (move * heavy.clip(lower=0)).fillna(0.0).ewm(halflife=5, adjust=False).mean()
    push_scale = push_raw.rolling(252, min_periods=126).std()
    push = np.tanh(push_raw / push_scale.where(push_scale > 1e-6))

    tilt = (habit * push).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Risk-sized holding, smaller when the stock or the market is stressed.
    vol_fast = ret.rolling(21, min_periods=15).std()
    vol_slow = ret.rolling(126, min_periods=42).std()
    vol = pd.concat([vol_fast, vol_slow], axis=1).max(axis=1) * np.sqrt(252)
    size = (0.20 / vol.where(vol > 1e-6)).clip(0, 1)

    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(mkt < mkt_avg, 0.6, 1.0), index=bars.index)

    target = size * regime * (0.65 + 0.55 * tilt)
    target = target.rolling(3, min_periods=1).mean()
    # Coarse steps cut needless small trades.
    target = (target * 10).round() / 10
    return target.fillna(0.0).clip(0.0, 1.0)
