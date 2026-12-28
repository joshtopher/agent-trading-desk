import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # The stock's own typical swing over a quarter.
    vol = ret.rolling(63, min_periods=42).std()
    quarter_swing = (vol * np.sqrt(63)).clip(lower=0.03)

    # Gap below the 52-week closing high, measured in those swings.
    high = close.rolling(252, min_periods=126).max()
    gap = (np.log(high / close) / quarter_swing).rolling(5, min_periods=1).mean()

    # Full size near the anchor, fading smoothly to a small core far below it.
    size = (1.0 - (gap - 0.35) / 1.5).clip(lower=0.1, upper=1.0)
    size = size.where(gap.notna(), 0.4)

    # Very volatile names get less money, so no single stock dominates risk.
    annual_vol = vol * np.sqrt(252)
    risk_scale = np.sqrt(0.25 / annual_vol).clip(upper=1.0).fillna(0.7)

    # The anchor effect is weaker when the whole market is far from its own high.
    mkt = bars["mkt_close"]
    mkt_high = mkt.rolling(252, min_periods=126).max()
    mkt_gap = 1.0 - mkt / mkt_high
    mkt_scale = pd.Series(1.0, index=bars.index)
    mkt_scale[mkt_gap > 0.08] = 0.75
    mkt_scale[mkt_gap > 0.15] = 0.55

    target = (size * risk_scale * mkt_scale).clip(0.0, 1.0).fillna(0.0)

    # Trade only on meaningful changes to keep costs low.
    held = 0.0
    out = np.zeros(len(target))
    for i, t in enumerate(target.to_numpy()):
        if abs(t - held) >= 0.2:
            held = t
        out[i] = held

    return pd.Series(out, index=bars.index)
