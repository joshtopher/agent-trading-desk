import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped assumption: a narrow or timed entry, mostly in cash, earns enough
    # after costs. This stays invested all the time and only changes the size.
    close = bars["close"]
    opn = bars["open"]
    high = bars["high"]
    low = bars["low"]
    mkt = bars["mkt_close"]

    # Share of each session's range that survived as net open-to-close movement.
    # Unsigned: up and down sessions count the same, overnight gaps are ignored.
    span = (high - low).where(high > low)
    body = ((close - opn).abs() / span).clip(0.0, 1.0)

    # Recent decisiveness against the stock's own longer habit.
    recent = body.rolling(42, min_periods=30).mean()
    norm = recent.rolling(252, min_periods=126).mean()
    spread = recent.rolling(252, min_periods=126).std()
    z = (recent - norm) / spread.where(spread > 0)
    z = z.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    z = z.rolling(10, min_periods=1).mean().clip(-1.5, 1.5)

    tilt = 0.6 + 0.3 * z  # between 0.15 and 1.0 (clipped below)

    # Size by the stock's own risk.
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=20).std()
    risk_scale = (0.018 / vol.where(vol > 0)).clip(upper=1.0).fillna(0.5)

    # Trim when the market is rough.
    mret = mkt.pct_change()
    mvol = mret.rolling(21, min_periods=10).std()
    calm_scale = (0.011 / mvol.where(mvol > 0)).clip(lower=0.35, upper=1.0).fillna(0.7)
    trend = mkt.rolling(200, min_periods=100).mean()
    trend_scale = pd.Series(np.where(mkt < trend, 0.7, 1.0), index=bars.index)

    target = (tilt * risk_scale * calm_scale * trend_scale).clip(0.0, 1.0)

    # Only move when the target has shifted enough, to keep costs low.
    values = target.fillna(0.0).to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, v in enumerate(values):
        if abs(v - held) >= 0.1:
            held = v
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
