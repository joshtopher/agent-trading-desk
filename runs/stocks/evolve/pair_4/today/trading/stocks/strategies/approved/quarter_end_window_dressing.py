import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = bars.index
    dates = pd.DatetimeIndex(idx)
    month = np.asarray(dates.month)
    day = np.asarray(dates.day)

    # Calendar windows: these depend only on the date itself.
    dressing = pd.Series((month % 3 == 0) & (day >= 10), index=idx)
    unwind = pd.Series((month % 3 == 1) & (day <= 20), index=idx)

    rank = (0.5 * bars["xs_rank_63"] + 0.5 * bars["xs_rank_126"])
    rank = rank.fillna(bars["xs_rank_63"]).fillna(0.5)

    # Freeze each stock's standing as it was just before the window opened,
    # so price moves inside the window do not churn the position.
    before_dressing = rank.where(~dressing).ffill().fillna(0.5)
    at_quarter_end = rank.where(~unwind).ffill().fillna(0.5)

    base = pd.Series(0.65, index=idx)
    base = base.mask(dressing, 0.65 + 0.70 * (before_dressing - 0.5))
    base = base.mask(unwind, 0.65 - 0.50 * (at_quarter_end - 0.5))

    # Risk throttle: cut size when the market is turbulent or below its long average.
    mkt = bars["mkt_close"]
    mret = mkt.pct_change()
    mvol = mret.rolling(20, min_periods=10).std()
    mvol_norm = mvol.rolling(252, min_periods=60).median()
    calm = (mvol_norm / mvol).clip(0.4, 1.0).fillna(0.8)

    slow = mkt.rolling(200, min_periods=60).mean()
    weak = (mkt < slow * 0.98)
    regime = pd.Series(1.0, index=idx).mask(weak, 0.7)

    # Smaller size for a stock that is unusually jumpy compared with its own past.
    ret = bars["close"].pct_change()
    svol = ret.rolling(40, min_periods=20).std()
    svol_norm = svol.rolling(252, min_periods=60).median()
    own = (svol_norm / svol).clip(0.6, 1.0).fillna(0.9)

    target = (base * calm * regime * own).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to keep turnover and costs low.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, v in enumerate(values):
        if abs(v - held) >= 0.12:
            held = round(v * 10) / 10.0
        out[i] = held

    return pd.Series(out, index=idx).clip(0.0, 1.0)
