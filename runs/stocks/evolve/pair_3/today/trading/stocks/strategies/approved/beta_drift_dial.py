import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Clip extreme days so one jump does not dominate the beta estimate.
    r = ret.clip(-0.12, 0.12)
    m = mkt.clip(-0.05, 0.05)

    def beta(window, min_periods):
        cov = r.rolling(window, min_periods=min_periods).cov(m)
        var = m.rolling(window, min_periods=min_periods).var()
        return cov / var.replace(0.0, np.nan)

    short_beta = beta(63, 50)
    long_beta = beta(252, 126)

    # Positive drift: the stock now leans on the market less than it usually does.
    # Divided by (1 + |long beta|) so high-beta names are not extreme by construction.
    drift = (long_beta - short_beta) / (1.0 + long_beta.abs())
    drift = drift.rolling(10, min_periods=1).mean().fillna(0.0)
    tilt = np.tanh(drift / 0.12)

    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.28 / vol).clip(0.3, 1.0).fillna(0.5)

    mc = bars["mkt_close"]
    mkt_avg = mc.rolling(200, min_periods=100).mean()
    market_scale = pd.Series(np.where(mc < mkt_avg, 0.7, 1.0), index=bars.index)

    target = ((0.55 + 0.4 * tilt) * vol_scale * market_scale).clip(0.0, 1.0)

    # No-trade band: move only when the target has shifted enough to pay for it.
    out = np.zeros(len(target))
    held = 0.0
    for i, t in enumerate(target.to_numpy()):
        if np.isfinite(t) and abs(t - held) >= 0.12:
            held = float(t)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
