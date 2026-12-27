import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Slow drift in baseline readership. Medians ignore one-off news spikes,
    # so this measures the lasting level of interest, not single events.
    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"].astype(float)
        log_views = np.log(views.where(views > 0))
        recent = log_views.rolling(63, min_periods=40).median()
        usual = log_views.rolling(252, min_periods=150).median()
        drift = recent - usual
        # Fading interest (negative drift) earns a larger holding.
        tilt = (0.55 - 1.8 * drift).clip(0.1, 1.0).fillna(0.5)
    else:
        tilt = pd.Series(0.5, index=bars.index)

    # Keep account risk in check: smaller holdings in volatile names.
    vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.28 / vol).clip(0.3, 1.0).fillna(0.5)

    # Mild trim when the whole market is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    market_scale = pd.Series(np.where(mkt < mkt_avg, 0.65, 1.0), index=bars.index)

    target = (tilt * vol_scale * market_scale).clip(0.0, 1.0)

    # No-trade band: only move when the target has shifted materially.
    held = 0.0
    out = np.zeros(len(bars))
    for i, value in enumerate(target.to_numpy()):
        if np.isfinite(value) and abs(value - held) >= 0.1:
            held = value
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
