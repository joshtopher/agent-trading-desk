import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Slow change in baseline attention. Medians ignore one-off news spikes.
    if "sig_wiki_views" in bars.columns:
        views = np.log1p(bars["sig_wiki_views"].astype(float).clip(lower=0))
    else:
        views = pd.Series(np.nan, index=bars.index)
    recent = views.rolling(42, min_periods=30).median()
    usual = views.rolling(252, min_periods=126).median()
    # +1 = readership well below its usual level (neglected), -1 = well above.
    neglect = (-(recent - usual) / 0.20).clip(-1.0, 1.0).fillna(0.0)

    base = 0.60 + 0.35 * neglect

    # Risk control: act every day, so exposure falls quickly in turbulence.
    vol = close.pct_change().rolling(42, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.28 / vol).clip(0.30, 1.0).fillna(0.5)

    market = bars["mkt_close"]
    slow = market.rolling(200, min_periods=100).mean()
    weak = market < slow
    market_scale = pd.Series(np.where(weak, 0.6, 1.0), index=bars.index)

    target = (base * vol_scale * market_scale).clip(0.0, 1.0)

    # Trade only when the target moves enough, to keep costs low.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if abs(want - held) >= 0.10:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
