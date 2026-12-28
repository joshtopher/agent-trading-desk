import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: what matters is how STABLE a stock's link to the market is,
    # not its recent price direction. No dip entries, no per-stock trend.
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Quarterly beta and the sampling noise expected in that estimate
    window = 63
    var_m = mkt.rolling(window).var()
    var_s = ret.rolling(window).var()
    cov = ret.rolling(window).cov(mkt)
    beta = cov / var_m
    resid_var = (var_s - beta * cov).clip(lower=0.0)
    noise_var = resid_var / (var_m * (window - 2))

    # Four non-overlapping quarters: observed beta variation versus pure noise
    betas = pd.concat([beta.shift(k * window) for k in range(4)], axis=1)
    noises = pd.concat([noise_var.shift(k * window) for k in range(4)], axis=1)
    observed = betas.var(axis=1, ddof=1, skipna=False)
    expected = noises.mean(axis=1, skipna=False)
    # The small floor keeps the ratio sensible for names that are the market (SPY)
    instability = observed / (expected + 0.002)
    instability = instability.rolling(42, min_periods=10).mean()

    # 1.0 for a stable beta, down to 0.4 for a clearly shifting one
    penalty = ((instability - 0.5) / 2.5).clip(0.0, 1.0)
    tilt = (1.0 - 0.6 * penalty).where(instability.notna(), 0.7)

    # Account-level risk control from the market only
    mkt_vol = mkt.rolling(20, min_periods=10).std() * np.sqrt(252)
    vol_scale = (0.14 / mkt_vol).clip(0.3, 1.0).fillna(0.7)
    slow = bars["mkt_close"].rolling(200, min_periods=100).mean()
    weak = bars["mkt_close"] < slow
    regime = pd.Series(np.where(weak, 0.65, 1.0), index=bars.index)

    target = (tilt * vol_scale * regime).clip(0.0, 1.0).to_numpy()

    # Only move when the target drifts far enough, to keep costs low
    out = np.zeros(len(target))
    held = 0.0
    for i, t in enumerate(target):
        if not np.isfinite(t):
            t = held
        if abs(t - held) >= 0.15:
            held = round(float(t) * 10) / 10
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
