import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: that a per-stock characteristic can pick which names are
    # safe to hold. Here the only input is how surprised the whole market was.
    mkt = bars["mkt_close"].ffill()
    ret = mkt.pct_change()

    # Each day's move is judged against the range that was normal BEFORE it,
    # so a shock in a quiet market counts as a bigger surprise.
    prior_vol = ret.rolling(63, min_periods=42).std().shift(1)
    z = (ret / prior_vol.replace(0.0, np.nan)).clip(-8.0, 8.0)

    # Only the part beyond an ordinary day counts. Up surprises also signal
    # unsettled news, but weigh less than down surprises.
    down = (-z - 1.75).clip(lower=0.0)
    up = (z - 2.25).clip(lower=0.0)
    shock = (down + 0.5 * up).fillna(0.0)

    # Undigested surprise: a running sum that fades with a three-week half-life.
    keep = 0.5 ** (1.0 / 15.0)
    load = np.empty(len(shock))
    total = 0.0
    for i, s in enumerate(shock.to_numpy()):
        total = total * keep + s
        load[i] = total

    exposure = pd.Series(1.0 / (1.0 + load ** 2), index=bars.index)

    # Coarse steps avoid paying costs for tiny daily changes as the load fades.
    exposure = (exposure * 4.0).round() / 4.0

    # Stay flat until the market's normal range can be estimated.
    exposure = exposure.where(prior_vol.notna(), 0.0)
    return exposure.fillna(0.0).clip(0.0, 1.0)
