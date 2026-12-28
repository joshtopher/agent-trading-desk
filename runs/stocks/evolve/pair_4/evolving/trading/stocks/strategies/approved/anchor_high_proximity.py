import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=40).std()

    # Distance below the 52-week high, in units of the stock's own quarterly swing
    high = close.rolling(252, min_periods=126).max()
    gap = np.log(high / close) / (vol * np.sqrt(63))

    # 1.0 when close to the high, fading to 0.0 when far below it
    near = ((1.6 - gap) / 1.3).clip(0.0, 1.0)
    target = 0.15 + 0.85 * near

    # A single outsized up day draws lottery buyers: trim for a month
    spike = ret.rolling(21, min_periods=21).max() / vol
    target = target.where(~(spike > 4.0), target * 0.6)

    # Smaller positions in jumpy stocks
    size = (0.017 / vol).clip(0.35, 1.0)
    target = target * size

    # Mild cut when the whole market is below its long average
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    target = target.where(~weak, target * 0.6)

    # Small core until there is enough history
    target = target.where(high.notna() & vol.notna(), 0.3)

    # Trade only on meaningful changes, to keep costs low
    values = target.to_numpy(dtype=float)
    out = np.zeros(len(values))
    held = 0.0
    for i, x in enumerate(values):
        if np.isfinite(x) and abs(x - held) >= 0.18:
            held = x
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
