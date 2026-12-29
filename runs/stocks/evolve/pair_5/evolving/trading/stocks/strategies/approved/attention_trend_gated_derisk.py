import numpy as np
import pandas as pd

# The five tunable numbers.
WEEK = 5            # recent attention window; 4 weeks is the market volatility span
HALF_YEAR = 126     # window for normal attention and for the market trend
SPREAD_PAD = 0.15   # stops very steady pages reacting to tiny moves
VOL_TARGET = 0.15   # annualised market volatility that allows a full position
BAND = 0.2          # smallest position change worth trading


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = bars.index

    # Abnormal attention: this week's views against the stock's own half-year
    # norm. Missing data counts as normal attention.
    attention = pd.Series(1.0, index=idx)
    if "sig_wiki_views" in bars.columns:
        views = np.log1p(bars["sig_wiki_views"].astype(float).clip(lower=0))
        recent = views.rolling(WEEK, min_periods=WEEK // 2 + 1).mean()
        history = views.rolling(HALF_YEAR, min_periods=HALF_YEAR // 3)
        spread = history.quantile(0.75) - history.quantile(0.25)
        surge = (recent - history.median()) / (spread + SPREAD_PAD)
        attention = (1.0 / (1.0 + surge.clip(lower=0.0))).fillna(1.0)

    # Market turbulence trim, to contain drawdown. It is lifted while the market
    # is above its half-year average, where high volatility is often a rebound.
    mkt = bars["mkt_close"]
    mkt_vol = mkt.pct_change().ewm(span=4 * WEEK, min_periods=2 * WEEK).std() * np.sqrt(252)
    market = (VOL_TARGET / mkt_vol).clip(upper=1.0).fillna(1.0)
    uptrend = mkt > mkt.rolling(HALF_YEAR, min_periods=HALF_YEAR // 3).mean()
    market = market.mask(uptrend, 1.0)

    raw = (attention * market).clip(0.0, 1.0)

    # Trade only on material changes, to limit costs.
    out = np.zeros(len(raw))
    held = 0.0
    for i, target in enumerate(raw.to_numpy()):
        if np.isfinite(target) and abs(target - held) >= BAND:
            held = target
        out[i] = held
    return pd.Series(out, index=idx).clip(0.0, 1.0)
