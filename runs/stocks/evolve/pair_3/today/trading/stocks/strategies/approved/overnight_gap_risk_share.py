import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    prev = close.shift(1)

    # Split each day's movement into the overnight gap and the trading session.
    gap = np.log(bars["open"] / prev).replace([np.inf, -np.inf], np.nan)
    session = np.log(close / bars["open"]).replace([np.inf, -np.inf], np.nan)

    # Cap single moves relative to recent noise so one earnings night
    # does not dominate the estimate for half a year.
    daily = np.log(close / prev).replace([np.inf, -np.inf], np.nan)
    cap = 4.0 * daily.rolling(126, min_periods=40).std().shift(1)
    gap_c = gap.abs().where(cap.isna() | (gap.abs() <= cap), cap)
    session_c = session.abs().where(cap.isna() | (session.abs() <= cap), cap)

    gap_var = (gap_c ** 2).rolling(126, min_periods=63).sum()
    session_var = (session_c ** 2).rolling(126, min_periods=63).sum()
    share = gap_var / (gap_var + session_var).replace(0, np.nan)

    # Low gap share -> high score. Unknown -> neutral.
    score = ((0.50 - share) / 0.30).clip(0.0, 1.0).fillna(0.5)
    raw = 0.20 + 0.70 * score

    # Lighter in wild names.
    vol = daily.rolling(42, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.28 / vol).clip(0.35, 1.0).fillna(0.5)

    # Lighter when the market is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    mkt_scale = pd.Series(np.where(mkt < mkt_avg, 0.6, 1.0), index=bars.index)

    target = (raw * vol_scale * mkt_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to keep costs down.
    out = np.zeros(len(target))
    held = 0.0
    for i, t in enumerate(target.to_numpy()):
        if abs(t - held) >= 0.10:
            held = t
        out[i] = held

    return pd.Series(out, index=bars.index)
