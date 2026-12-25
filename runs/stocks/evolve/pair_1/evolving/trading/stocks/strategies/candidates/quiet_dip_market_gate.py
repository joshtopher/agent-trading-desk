import numpy as np
import pandas as pd

SHORT = 5      # dip and attention-spike window
NORMAL = 60    # window for usual noise, page views and market level
DIP = 1.0      # dip size, in units of normal 5-day noise
SPIKE = 2.0    # page views this many times usual count as a spike
HOLD = 20      # days held after the latest quiet dip


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    vol = close.pct_change().rolling(NORMAL, min_periods=NORMAL // 2).std()

    # Recent move relative to the stock's own normal noise
    dip_score = (close / close.shift(SHORT) - 1.0) / (vol * np.sqrt(SHORT))

    # Attention spike: any recent day far above usual page views.
    # Missing data counts as "no spike".
    quiet = pd.Series(True, index=bars.index)
    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"].astype(float)
        usual = views.rolling(NORMAL, min_periods=NORMAL // 2).median()
        spike = (views / usual.where(usual > 0)).rolling(SHORT, min_periods=1).max()
        quiet = ~(spike > SPIKE)

    entry = (dip_score < -DIP) & quiet

    # Long if there was a quiet dip in the last HOLD days
    held = entry.astype(float).rolling(HOLD, min_periods=1).max()

    # Market gate: flat while SPY is below its own recent average
    market = bars["mkt_close"]
    healthy = market > market.rolling(NORMAL, min_periods=NORMAL // 2).mean()

    return held.where(healthy, 0.0).fillna(0.0)
