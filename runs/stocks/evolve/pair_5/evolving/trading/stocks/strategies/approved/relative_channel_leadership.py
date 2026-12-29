import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: fresh leadership against the market persists. Weakness is
    # never bought, and nothing is held without evidence of strength.
    close = bars["close"]
    ratio = close / bars["mkt_close"]

    # Channel on the relative line, built from prior days only
    upper = ratio.shift(1).rolling(63, min_periods=63).max()
    lower = ratio.shift(1).rolling(63, min_periods=63).min()

    state = pd.Series(np.nan, index=bars.index)
    state[ratio > upper] = 1.0
    state[ratio < lower] = 0.0
    state = state.ffill().fillna(0.0)

    # Size by the stock's own risk, then cut when the whole market is turbulent
    stock_vol = close.pct_change().rolling(42, min_periods=21).std() * np.sqrt(252)
    mkt_vol = bars["mkt_close"].pct_change().rolling(21, min_periods=15).std() * np.sqrt(252)

    stock_size = (0.25 / stock_vol).clip(upper=1.0)
    mkt_size = (0.16 / mkt_vol).clip(upper=1.0)

    target = state * stock_size * mkt_size
    # Coarse steps to avoid paying costs on tiny resizes
    target = (target * 5.0).round() / 5.0

    return target.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 1.0)
