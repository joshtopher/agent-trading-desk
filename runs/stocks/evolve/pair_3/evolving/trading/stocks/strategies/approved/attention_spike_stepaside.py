import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: no price-based entry timing. Be invested by default and
    # step back only when public attention to the company is abnormal.
    close = bars["close"]
    ret = close.pct_change()

    # Volatility sizing: use the higher of fast and slow estimates so that
    # exposure falls quickly and recovers slowly.
    vol_fast = ret.rolling(20, min_periods=15).std() * np.sqrt(252)
    vol_slow = ret.rolling(63, min_periods=40).std() * np.sqrt(252)
    vol = pd.concat([vol_fast, vol_slow], axis=1).max(axis=1)
    size = (0.20 / vol).clip(upper=1.0)

    # Abnormal attention: last week of views against the stock's own
    # half-year norm. Missing data is treated as normal attention.
    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"].astype(float).where(lambda v: v > 0)
        recent = views.rolling(5, min_periods=3).mean()
        normal = views.rolling(126, min_periods=60).median()
        surge = recent / normal
    else:
        surge = pd.Series(np.nan, index=bars.index)

    # Full weight up to 1.15x normal, falling to 0.15 at 1.9x and above.
    calm = 1.0 - (surge - 1.15) / (1.9 - 1.15) * 0.85
    calm = calm.clip(lower=0.15, upper=1.0).fillna(1.0)

    # Mild market-wide brake to contain broad selloffs.
    mkt = bars["mkt_close"]
    trend = mkt.rolling(200, min_periods=100).mean()
    brake = pd.Series(np.where(mkt < trend, 0.6, 1.0), index=bars.index)

    target = (size * calm * brake).fillna(0.0).clip(0.0, 1.0)

    # Trade only on material changes, to keep costs low.
    out = np.zeros(len(target))
    held = 0.0
    for i, want in enumerate(target.to_numpy()):
        if want == 0.0 or abs(want - held) >= 0.15:
            held = float(want)
        out[i] = held

    return pd.Series(out, index=bars.index)
