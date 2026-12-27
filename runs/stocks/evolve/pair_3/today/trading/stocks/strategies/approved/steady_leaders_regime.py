import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Six-month relative rank, lightly smoothed to avoid flip-flopping.
    rank = bars["xs_rank_126"].rolling(10, min_periods=10).mean()

    # Hysteresis: enter in the top third, leave only once below the middle.
    state = pd.Series(np.nan, index=bars.index)
    state[rank > 0.66] = 1.0
    state[rank < 0.50] = 0.0
    state = state.ffill().fillna(0.0)

    # Inverse-volatility sizing, in coarse steps so small changes do not trade.
    vol = close.pct_change().rolling(63, min_periods=40).std() * np.sqrt(252)
    size = (0.25 / vol).clip(upper=1.0)
    size = (size * 4).round() / 4
    size = size.fillna(0.0)

    # Market regime with a 2% band around the 200-day average.
    ma = mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.nan, index=bars.index)
    regime[mkt > ma * 1.01] = 1.0
    regime[mkt < ma * 0.99] = 0.25
    regime = regime.ffill().fillna(1.0)

    signal = state * size * regime
    return signal.clip(0.0, 1.0).fillna(0.0)
