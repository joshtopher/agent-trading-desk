import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    trend_days = 200
    exit_band = 0.95
    swing_days = 5
    risk_target = 0.02
    vol_days = 20

    def latch(start: pd.Series, stop: pd.Series) -> pd.Series:
        # 1 from a start day until a stop day, using only past and current bars.
        state = pd.Series(np.nan, index=bars.index)
        state[start] = 1.0
        state[stop] = 0.0
        return state.ffill().fillna(0.0)

    # Core: hold a stock in a long uptrend, with a buffer so it does not flicker.
    average = close.rolling(trend_days).mean()
    trend = latch(close > average, close < average * exit_band)

    # Dip: buy when the market closes at a short-term low, sell on its rebound.
    washout = mkt <= mkt.rolling(swing_days).min()
    recovered = mkt > mkt.rolling(swing_days).mean()
    dip = latch(washout & ~recovered, recovered)

    on = (trend > 0) | (dip > 0)

    # Size down volatile names; fixed at entry to avoid daily churn.
    vol = close.pct_change().rolling(vol_days).std()
    size = (risk_target / vol).clip(upper=1.0).fillna(0.0)
    entry = on & ~on.shift(1, fill_value=False)
    held_size = size.where(entry).ffill().fillna(0.0)

    return held_size.where(on, 0.0).clip(0.0, 1.0)
