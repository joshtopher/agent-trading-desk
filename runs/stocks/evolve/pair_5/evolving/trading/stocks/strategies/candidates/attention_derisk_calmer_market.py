import numpy as np
import pandas as pd

# The five tunable numbers.
WEEK = 5            # recent attention window; market volatility uses four weeks
HALF_YEAR = 126     # each stock's own attention norm
CUT = 0.5           # surge tolerated, cut per unit of surge, and lowest multiplier
MARKET_VOL = 0.20   # annualised SPY volatility above which exposure is trimmed
STEP = 0.2          # smallest change that matters (trade band and spread floor)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Stay invested by default. Attention is a risk forecast, not an entry trigger.
    idx = bars.index

    # 1. The past week's page views against the stock's own half-year norm.
    #    Missing data is treated as normal attention.
    attention = pd.Series(1.0, index=idx)
    if "sig_wiki_views" in bars.columns:
        views = np.log1p(bars["sig_wiki_views"].astype(float).clip(lower=0))
        recent = views.rolling(WEEK, min_periods=1).mean()
        history = views.rolling(HALF_YEAR, min_periods=HALF_YEAR // 3)
        spread = history.quantile(0.75) - history.quantile(0.25)
        surge = (recent - history.median()) / spread.clip(lower=STEP)
        attention = (1.0 - CUT * (surge - CUT)).clip(CUT, 1.0).fillna(1.0)

    # 2. Trim only when the market is clearly turbulent.
    mkt_ret = bars["mkt_close"].pct_change()
    mkt_vol = mkt_ret.ewm(span=4 * WEEK, min_periods=WEEK).std() * np.sqrt(252)
    market = (MARKET_VOL / mkt_vol).clip(CUT, 1.0).fillna(1.0)

    raw = attention * market

    # Trade only on material changes, to limit costs.
    out = np.zeros(len(raw))
    held = 0.0
    for i, target in enumerate(raw.to_numpy()):
        if np.isfinite(target) and (abs(target - held) >= STEP or (target == 1.0 and held < 1.0)):
            held = target
        out[i] = held
    return pd.Series(out, index=idx).clip(0.0, 1.0)
