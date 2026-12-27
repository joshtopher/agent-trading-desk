import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    high, low, close = bars["high"], bars["low"], bars["close"]
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    # Failed downside probe: traded under yesterday's low, closed back above it.
    defended = ((low < prev_low) & (close > prev_low)).astype(float)
    # Failed upside probe: traded over yesterday's high, closed back below it.
    refused = ((high > prev_high) & (close < prev_high)).astype(float)

    d = defended.rolling(126, min_periods=42).sum()
    r = refused.rolling(126, min_periods=42).sum()
    # The +5 shrinks the balance toward zero when there are few probes.
    balance = (d - r) / (d + r + 5.0)
    tilt = (0.5 + 2.5 * balance).clip(0.0, 1.0).fillna(0.5)

    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252)
    vol_scale = (0.25 / vol).clip(0.3, 1.0).fillna(0.5)

    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=60).mean()
    mkt_scale = pd.Series(np.where(mkt < mkt_avg, 0.5, 1.0), index=bars.index)

    target = ((0.2 + 0.8 * tilt) * vol_scale * mkt_scale).clip(0.0, 1.0)

    # No-trade band: move only when the target has shifted enough to pay for it.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, x in enumerate(values):
        if np.isfinite(x) and abs(x - held) >= 0.1:
            held = float(x)
        out[i] = held

    return pd.Series(out, index=bars.index)
