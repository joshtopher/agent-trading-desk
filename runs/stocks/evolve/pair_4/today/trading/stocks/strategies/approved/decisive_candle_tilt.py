import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: stay invested and size by the QUALITY of price formation,
    # not by direction, dips or past returns.
    span = (bars["high"] - bars["low"]).astype(float)
    body = (bars["close"] - bars["open"]).abs().astype(float)

    # Share of each day's range that survives as a net open-to-close move.
    # The sign is deliberately ignored.
    efficiency = (body / span.where(span > 0)).clip(0.0, 1.0).fillna(0.5)

    recent = efficiency.rolling(63, min_periods=42).mean()
    norm = efficiency.rolling(252, min_periods=126).mean()
    noise = efficiency.rolling(252, min_periods=126).std() / np.sqrt(63.0)

    # Level compared with a fixed neutral point, plus change versus own norm.
    level = (recent - 0.49).fillna(0.0)
    change = ((recent - norm) / noise.where(noise > 0)).clip(-2.0, 2.0).fillna(0.0)
    tilt = (0.72 + 5.0 * level + 0.08 * change).clip(0.25, 1.0)

    # Risk control: the whole book shrinks when the market is turbulent or broken.
    mkt = bars["mkt_close"].astype(float).ffill()
    mkt_ret = mkt.pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=15).std() * np.sqrt(252.0)
    vol_scale = (0.14 / mkt_vol.where(mkt_vol > 0)).clip(0.3, 1.0).fillna(0.7)
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    trend_scale = pd.Series(np.where(mkt < mkt_avg, 0.65, 1.0), index=bars.index)

    target = (tilt * vol_scale * trend_scale).clip(0.0, 1.0).fillna(0.0)

    # Only trade when the desired position has moved enough to be worth the cost.
    held = 0.0
    out = np.zeros(len(target))
    for i, want in enumerate(target.to_numpy()):
        if abs(want - held) >= 0.15:
            held = round(float(want) * 20.0) / 20.0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
