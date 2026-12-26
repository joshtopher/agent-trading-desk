import numpy as np
import pandas as pd

TREND_DAYS = 200
WASHOUT_DAYS = 3
WASHOUT_LEVEL = 0.2
RECOVERY_DAYS = 5
CORE_SIZE = 0.5


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # The stock's own long-term trend is the only health check.
    stock_up = close > close.rolling(TREND_DAYS).mean()

    # Market washout: little of SPY's recent movement was upward.
    move = mkt.diff()
    gain = move.clip(lower=0).rolling(WASHOUT_DAYS).sum()
    total = move.abs().rolling(WASHOUT_DAYS).sum()
    washout = gain / total.replace(0, np.nan) < WASHOUT_LEVEL

    # Recovery: the index is back above its short average.
    recovered = mkt > mkt.rolling(RECOVERY_DAYS).mean()

    # Dip trade: opens on a washout in a healthy stock, closes on recovery.
    state = pd.Series(np.nan, index=bars.index)
    state[washout & stock_up] = 1.0
    state[recovered] = 0.0
    dip = state.ffill().fillna(0.0)

    core = stock_up.astype(float) * CORE_SIZE

    return pd.Series(np.maximum(dip, core), index=bars.index).clip(0.0, 1.0)
