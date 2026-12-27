import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: size by how much risk a name adds to the book, not by waiting
    # for a special entry setup. Every input uses data up to day t only.
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Coupling to the market now, against this stock's own usual level.
    corr = ret.rolling(63, min_periods=40).corr(mkt)
    corr = corr.replace([np.inf, -np.inf], np.nan).clip(-1.0, 1.0)
    usual = corr.rolling(252, min_periods=63).mean()
    shift = (corr - usual).fillna(0.0)
    level = corr.fillna(0.5)

    # Mostly the change in coupling, with a smaller weight on its level.
    tilt = (0.80 - 1.20 * shift + 0.30 * (0.5 - level)).clip(0.35, 1.0)

    # Mild risk control so a single wild name or a long slump cannot dominate.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.25 / vol.replace(0.0, np.nan)).clip(0.25, 1.0).fillna(0.4)

    mkt_close = bars["mkt_close"]
    long_avg = mkt_close.rolling(200, min_periods=100).mean()
    slump = (mkt_close < long_avg).to_numpy()
    regime = pd.Series(np.where(slump, 0.65, 1.0), index=bars.index)

    target = (tilt * size * regime).rolling(5, min_periods=1).mean()
    target = target.fillna(0.0).clip(0.0, 1.0)

    # Trade only when the target has moved enough to be worth the cost.
    held = 0.0
    out = np.zeros(len(target))
    for i, x in enumerate(target.to_numpy()):
        if abs(x - held) >= 0.08:
            held = x
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
