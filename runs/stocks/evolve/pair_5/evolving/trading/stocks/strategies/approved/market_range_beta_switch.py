import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Market state from SPY's own range, with hysteresis: the latest extreme wins.
    new_high = mkt >= mkt.rolling(40, min_periods=40).max()
    new_low = mkt <= mkt.rolling(40, min_periods=40).min()
    state = pd.Series(np.nan, index=bars.index)
    state[new_high] = 1.0
    state[new_low] = 0.0
    state = state.ffill().fillna(1.0)

    # Trailing beta to the market, using past and current bars only.
    r = close.pct_change()
    m = mkt.pct_change()
    cov = r.rolling(126, min_periods=60).cov(m)
    var = m.rolling(126, min_periods=60).var()
    beta = (cov / var.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    beta = beta.fillna(1.0)

    # Broken market: hold less of the stocks that move most with it.
    defensive = (1.0 - 0.6 * beta).clip(0.0, 0.8)
    # Coarse steps so small beta drift does not cause churn.
    defensive = (defensive * 5.0).round() / 5.0

    position = defensive.where(state < 0.5, 0.8)
    return position.fillna(0.0).clip(0.0, 1.0)
