import numpy as np
import pandas as pd

LONG = 200       # trend window
SHORT = 5        # washout and recovery window
WASHOUT = 0.2    # max share of recent market movement that was upward
CORE = 0.5       # size of the standing trend position
BREAK = 0.95     # exit below this fraction of the long average


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    mkt_up = mkt > mkt.rolling(LONG).mean()
    stock_avg = close.rolling(LONG).mean()
    stock_up = close > stock_avg

    # Market washout: recent SPY movement was almost all downward.
    move = mkt.diff()
    gain = move.clip(lower=0).rolling(SHORT).sum()
    total = move.abs().rolling(SHORT).sum()
    washout = gain / total.replace(0, np.nan) < WASHOUT

    # Dips are bought in any market regime; the stock's own trend is the filter.
    enter = (washout & stock_up).to_numpy()
    recovered = (mkt > mkt.rolling(SHORT).mean()).to_numpy()
    healthy = (mkt_up & stock_up).to_numpy()
    broken = (close < stock_avg * BREAK).to_numpy()

    out = np.zeros(len(bars))
    dip_on = False
    core_on = False

    for i in range(len(bars)):
        if not core_on and healthy[i]:
            core_on = True
        elif core_on and (broken[i] or (not healthy[i] and not recovered[i])):
            core_on = False

        if dip_on:
            if recovered[i] or broken[i]:
                dip_on = False
        elif enter[i]:
            dip_on = True

        if dip_on:
            out[i] = 1.0
        elif core_on:
            out[i] = CORE

    return pd.Series(out, index=bars.index)
