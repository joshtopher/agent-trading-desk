import numpy as np
import pandas as pd

SHORT = 5      # attention-spike window; positions are held for at least two of these
NORMAL = 60    # window defining a stock's usual page views
TREND = 200    # long-term trend window
SPIKE = 2.0    # page views this many times usual count as a spike


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    trend = close > close.rolling(TREND, min_periods=TREND // 2).mean()

    # Attention spike: any recent day far above the usual page views.
    # Missing data counts as "no spike".
    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"].astype(float)
        usual = views.rolling(NORMAL, min_periods=NORMAL // 2).median()
        spike = (views / usual.where(usual > 0)).rolling(SHORT, min_periods=1).max()
        quiet = ~(spike > SPIKE)
    else:
        quiet = pd.Series(True, index=bars.index)

    entry = (trend & quiet).astype(float)

    # Hold while the stock qualifies, and for a minimum period after,
    # so that small crossings of the trend line do not cause churn
    held = entry.rolling(2 * SHORT, min_periods=1).max()

    return pd.Series(np.asarray(held, dtype=float), index=bars.index)
