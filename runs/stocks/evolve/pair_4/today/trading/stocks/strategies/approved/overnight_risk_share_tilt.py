import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: no waiting in cash for a selloff to reverse.
    # The position is held continuously and only resized.
    close = bars["close"].astype(float)
    open_ = bars["open"].astype(float)

    gap = np.log(open_ / close.shift(1)).replace([np.inf, -np.inf], np.nan)
    session = np.log(close / open_).replace([np.inf, -np.inf], np.nan)

    # Cap each move at a multiple of the stock's usual daily move, so a single
    # earnings gap does not dominate the whole window.
    daily = np.log(close / close.shift(1)).replace([np.inf, -np.inf], np.nan)
    cap = 5.0 * daily.abs().rolling(126, min_periods=40).median().shift(1)
    cap = cap.fillna(0.10).clip(lower=0.01)
    gap_sq = np.minimum(gap.abs(), cap) ** 2
    ses_sq = np.minimum(session.abs(), cap) ** 2

    gap_var = gap_sq.rolling(63, min_periods=42).sum()
    total_var = gap_var + ses_sq.rolling(63, min_periods=42).sum()
    share = gap_var / total_var.replace(0.0, np.nan)

    # Compare with the stock's own past norm (businesses differ in level).
    norm = share.rolling(504, min_periods=126).mean()
    spread = share.rolling(504, min_periods=126).std()
    z = ((share - norm) / spread.replace(0.0, np.nan)).clip(-2.0, 2.0)
    z = z.fillna(0.0)

    # A smaller term for the level itself: gap-heavy names get a bit less.
    level = ((share - 0.35) / 0.15).clip(-1.0, 1.0).fillna(0.0)

    tilt = (0.75 - 0.22 * z - 0.12 * level).clip(0.25, 1.0)

    # Overall size: trim when the market is turbulent or below its long average.
    mkt = bars["mkt_close"].astype(float)
    mkt_ret = mkt.pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=15).std() * np.sqrt(252.0)
    vol_scale = (0.16 / mkt_vol).clip(0.35, 1.0).fillna(0.7)
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    trend_scale = pd.Series(np.where(mkt < mkt_avg, 0.75, 1.0), index=bars.index)

    raw = (tilt * vol_scale * trend_scale).clip(0.0, 1.0).fillna(0.0)

    # Hysteresis: only move when the target drifts far enough, to limit costs.
    values = raw.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, target in enumerate(values):
        if abs(target - held) >= 0.15:
            held = round(float(target) * 10.0) / 10.0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
