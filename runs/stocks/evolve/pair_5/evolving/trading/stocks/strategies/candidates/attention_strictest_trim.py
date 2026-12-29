import numpy as np
import pandas as pd

WEEK = 5            # days of recent attention
HALF_YEAR = 126     # days that define normal attention
MARKET_SPAN = 20    # days of market turbulence
VOL_TARGET = 0.15   # annualised market volatility tolerated at full size
TRADE_BAND = 0.2    # smallest position change worth paying for


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = bars.index

    # Attention: full size up to a one-deviation surge, then shrink in
    # proportion. Missing data counts as normal attention.
    attention = pd.Series(1.0, index=idx)
    if "sig_wiki_views" in bars.columns:
        views = np.log1p(bars["sig_wiki_views"].astype(float).clip(lower=0))
        recent = views.rolling(WEEK, min_periods=1).mean()
        history = views.rolling(HALF_YEAR, min_periods=MARKET_SPAN)
        spread = history.std()
        surge = (recent - history.median()) / spread.where(spread > 0)
        attention = (1.0 / surge.clip(lower=1.0)).fillna(1.0)

    # Market turbulence: scale down when SPY is more volatile than the target.
    mkt_ret = bars["mkt_close"].pct_change()
    mkt_vol = mkt_ret.ewm(span=MARKET_SPAN, min_periods=WEEK).std() * np.sqrt(252)
    market = (VOL_TARGET / mkt_vol).clip(upper=1.0).fillna(1.0)

    # Take the stricter warning; do not compound the two.
    raw = np.minimum(attention, market).clip(0.0, 1.0)

    # Trade only on material changes, to limit costs.
    out = np.zeros(len(raw))
    held = 0.0
    for i, target in enumerate(raw.to_numpy()):
        if np.isfinite(target) and abs(target - held) >= TRADE_BAND:
            held = target
        out[i] = held
    return pd.Series(out, index=idx)
