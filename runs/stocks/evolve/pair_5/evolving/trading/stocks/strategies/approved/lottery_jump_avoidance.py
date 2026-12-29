import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold by default; step away from stocks with lottery-like upside jumps.

    Every input is a trailing window, so day t uses data up to day t only.
    """
    ret = bars["close"].pct_change()

    def mean_top3(x):
        return np.sort(x)[-3:].mean()

    # Size of the best and worst days over the last two months
    best = ret.rolling(42, min_periods=42).apply(mean_top3, raw=True)
    worst = (-ret).rolling(42, min_periods=42).apply(mean_top3, raw=True)

    # The stock's own normal daily move over the past year
    typical = ret.abs().rolling(252, min_periods=126).median()

    # How far the best days stand out from a normal day (about 3 is ordinary)
    jumpiness = best / typical.replace(0.0, np.nan)
    jump_weight = ((5.5 - jumpiness) / 2.0).clip(0.0, 1.0)

    # Extra cut when upside jumps are clearly larger than downside ones
    tilt = best / worst.replace(0.0, np.nan)
    tilt_weight = ((1.7 - tilt) / 0.6).clip(0.25, 1.0)

    # Market-wide risk control, to limit deep drawdowns
    mkt_ret = bars["mkt_close"].pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=21).std() * np.sqrt(252)
    mkt_weight = (0.15 / mkt_vol).clip(0.2, 1.0)

    target = (jump_weight * tilt_weight * mkt_weight).fillna(0.0)

    # Trade only on meaningful changes, to keep costs low
    out = np.zeros(len(target))
    held = 0.0
    for i, t in enumerate(target.to_numpy()):
        step = round(t * 4.0) / 4.0
        if step == 0.0 or abs(t - held) >= 0.2:
            held = step
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
