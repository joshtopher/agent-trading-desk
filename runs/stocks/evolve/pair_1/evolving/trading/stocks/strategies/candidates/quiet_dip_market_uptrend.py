import numpy as np
import pandas as pd

SHORT = 5      # dip and attention-spike window; positions are held for two of these
NORMAL = 60    # window defining a stock's usual noise and page views
DIP = 1.0      # dip size, in units of normal 5-day noise
SPIKE = 2.0    # page views this many times usual count as a spike
TREND = 200    # market trend window


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    vol = close.pct_change().rolling(NORMAL, min_periods=NORMAL // 2).std()

    # Size of the recent move relative to the stock's own normal noise
    dip_score = (close / close.shift(SHORT) - 1.0) / (vol * np.sqrt(SHORT))

    # Attention spike: any recent day far above the usual page views.
    # Missing data counts as "no spike".
    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"].astype(float)
        usual = views.rolling(NORMAL, min_periods=NORMAL // 2).median()
        spike = (views / usual.where(usual > 0)).rolling(SHORT, min_periods=1).max()
        quiet = ~(spike > SPIKE)
    else:
        quiet = pd.Series(True, index=bars.index)

    # Only open positions while the market is above its long-run average
    market = bars["mkt_close"]
    uptrend = market > market.rolling(TREND, min_periods=NORMAL).mean()

    entry = ((dip_score < -DIP) & quiet & uptrend).to_numpy()

    # Enter at full size and hold for a fixed period
    out = np.zeros(len(bars))
    days_left = 0
    for i in range(len(bars)):
        if days_left > 0:
            days_left -= 1
        elif entry[i]:
            days_left = 2 * SHORT
        out[i] = 1.0 if days_left > 0 else 0.0

    return pd.Series(out, index=bars.index)
