import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    ret = np.log(close / close.shift(1))
    mret = np.log(mkt / mkt.shift(1))

    # Beta = slow correlation times faster volatility ratio.
    # 3-day returns reduce the effect of asynchronous one-day noise.
    r3 = ret.rolling(3).sum()
    m3 = mret.rolling(3).sum()
    corr = r3.rolling(504, min_periods=126).corr(m3)
    vol_s = ret.rolling(126, min_periods=63).std()
    vol_m = mret.rolling(126, min_periods=63).std()
    beta = corr * vol_s / vol_m.replace(0.0, np.nan)
    beta = 0.7 * beta + 0.3  # shrink toward 1

    # Full weight at beta <= 0.7, nothing at beta >= 1.3
    weight = ((1.3 - beta) / 0.6).clip(0.0, 1.0)

    # Cap the risk any single volatile name can contribute
    ann_vol = ret.rolling(63, min_periods=42).std() * np.sqrt(252)
    size = (0.28 / ann_vol.replace(0.0, np.nan)).clip(upper=1.0)

    # Market risk overlay: gradual, never an entry trigger
    mkt_vol = mret.rolling(21, min_periods=21).std() * np.sqrt(252)
    calm = (0.17 / mkt_vol.replace(0.0, np.nan)).clip(upper=1.0)
    trend = (mkt / mkt.rolling(200, min_periods=100).mean() - 1.0)
    trend_scale = (0.7 + trend * 10.0).clip(0.4, 1.0)

    raw = (weight * size * calm * trend_scale).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    smooth = raw.rolling(5, min_periods=1).mean().to_numpy()

    # Trade only on material changes to keep costs low
    out = np.zeros(len(smooth))
    pos = 0.0
    for i, target in enumerate(smooth):
        if abs(target - pos) >= 0.15:
            pos = round(target * 5.0) / 5.0
        elif target < 0.05:
            pos = 0.0
        out[i] = pos

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
