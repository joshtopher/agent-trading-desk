import numpy as np
import pandas as pd

RECENT = 5        # days of attention being judged
NORM = 126        # half-year window for "normal"
STRENGTH = 0.5    # surge allowed before cutting, cut per unit, and lowest volatility cap
VOL_TARGET = 0.3  # annualised volatility above which a stock is held smaller
BAND = 0.2        # smallest position change traded, smallest spread and attention size


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Stay invested by default. Attention is a risk forecast, not an entry trigger.
    idx = bars.index
    min_norm = NORM // 3

    # 1. Abnormal attention against the stock's own norm. Missing data is normal.
    if "sig_wiki_views" in bars.columns:
        views = np.log1p(bars["sig_wiki_views"].astype(float).clip(lower=0))
        recent = views.rolling(RECENT, min_periods=RECENT // 2 + 1).mean()
        window = views.rolling(NORM, min_periods=min_norm)
        spread = (window.quantile(0.75) - window.quantile(0.25)).clip(lower=BAND)
        surge = (recent - window.median()) / spread
        attention = (1.0 - STRENGTH * (surge - STRENGTH)).clip(BAND, 1.0).fillna(1.0)
    else:
        attention = pd.Series(1.0, index=idx)

    # 2. A slow, mild cap for structurally wild names.
    ret = bars["close"].pct_change()
    own_vol = ret.rolling(NORM, min_periods=min_norm).std() * np.sqrt(252)
    cap = (VOL_TARGET / own_vol).clip(STRENGTH, 1.0).fillna(STRENGTH)

    raw = (attention * cap).clip(0.0, 1.0)

    # Trade only on material changes, to limit costs.
    out = np.zeros(len(raw))
    held = 0.0
    for i, target in enumerate(raw.to_numpy()):
        if np.isfinite(target) and abs(target - held) >= BAND:
            held = target
        out[i] = held
    return pd.Series(out, index=idx).clip(0.0, 1.0)
