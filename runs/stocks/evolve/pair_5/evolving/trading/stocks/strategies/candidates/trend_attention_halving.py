import numpy as np
import pandas as pd

# The five tunable numbers.
WEEK = 5            # days of recent attention
HALF_YEAR = 126     # window for "normal" attention and the market trend
SURGE = 1.0         # surge size, in usual spreads, that counts as abnormal
SPREAD_FLOOR = 0.15 # stops very steady pages reacting to tiny moves
CUT = 0.5           # exposure multiplier for each warning


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Stay invested by default; each warning halves the position.
    position = pd.Series(1.0, index=bars.index)
    enough = HALF_YEAR // 3

    # 1. Abnormal attention against the stock's own half-year norm.
    #    Missing data compares as False, so it counts as normal.
    if "sig_wiki_views" in bars.columns:
        views = np.log1p(bars["sig_wiki_views"].astype(float).clip(lower=0))
        recent = views.rolling(WEEK, min_periods=WEEK // 2 + 1).mean()
        history = views.rolling(HALF_YEAR, min_periods=enough)
        spread = history.quantile(0.75) - history.quantile(0.25)
        surge = (recent - history.median()) / spread.clip(lower=SPREAD_FLOOR)
        position = position.where(~(surge > SURGE), position * CUT)

    # 2. Market downtrend: SPY below its own half-year average.
    market = bars["mkt_close"]
    trend = market.rolling(HALF_YEAR, min_periods=enough).mean()
    position = position.where(~(market < trend), position * CUT)

    return position.clip(0.0, 1.0)
