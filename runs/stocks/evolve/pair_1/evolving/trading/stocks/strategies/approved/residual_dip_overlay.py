import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: earlier rejected ideas sat mostly in cash waiting for narrow entry
    # windows. Here a core is always held and dips only change its size.
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()
    mret = mkt.pct_change()

    # Beta-adjusted (stock-specific) return, using only past and current bars.
    beta = ret.rolling(126, min_periods=40).cov(mret) / mret.rolling(126, min_periods=40).var()
    beta = beta.clip(0.0, 3.0).fillna(1.0)
    resid = ret - beta * mret

    # Size of the last 5 days' stock-specific move against its usual size.
    # The beta used above includes today, which is known at today's close.
    resid_sd = resid.rolling(63, min_periods=40).std()
    z = resid.rolling(5).sum() / (resid_sd * np.sqrt(5.0))
    # SPY against itself leaves only rounding noise, so it gets no dip signal.
    z = z.where(resid_sd > 1e-5, 0.0).fillna(0.0)

    # 0 for no dip, 1 for a two-standard-deviation dip. Very large drops are
    # more often real news, so the add fades out beyond three deviations.
    depth = -z
    dip = ((depth - 0.5) / 1.5).clip(0.0, 1.0)
    fade = (1.0 - (depth - 3.0) / 1.5).clip(0.0, 1.0)
    dip = dip * fade

    # Volatility sizing for the stock and for the market as a whole.
    vol = ret.rolling(42, min_periods=20).std() * np.sqrt(252.0)
    size = (0.22 / vol).clip(0.0, 1.0)
    mvol = mret.rolling(20, min_periods=15).std() * np.sqrt(252.0)
    mscale = (0.16 / mvol).clip(0.4, 1.0).fillna(0.7)
    below = mkt < mkt.rolling(200, min_periods=100).mean()
    mscale = mscale.where(~below, mscale * 0.7)

    target = (size * mscale * (0.5 + 0.7 * dip)).clip(0.0, 1.0).fillna(0.0)
    # A short average spreads entries and exits over a few days.
    target = target.rolling(3, min_periods=1).mean()

    # Trade only when the target moves enough, to keep costs down.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, t in enumerate(values):
        if abs(t - held) > 0.07 or (t == 0.0 and held > 0.0):
            held = t
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
