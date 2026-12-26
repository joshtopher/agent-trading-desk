import numpy as np
import pandas as pd

FAST = 20      # short volatility window
SLOW = 100     # long volatility and market trend window
RISK = 0.20    # annualised volatility budget per position
BAND = 0.20    # resize only when the target moves more than this


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"]
    mret = mkt.pct_change()

    # Market stress needs both a downtrend and rising volatility.
    falling = mkt < mkt.rolling(SLOW).mean()
    rising_vol = mret.rolling(FAST).std() > mret.rolling(SLOW).std()
    stress = (falling & rising_vol).to_numpy()

    # Size from the higher of the short and long volatility estimates.
    vol = np.maximum(ret.rolling(FAST).std(), ret.rolling(SLOW).std())
    size = (RISK / (vol * np.sqrt(252))).clip(upper=1.0).to_numpy()

    out = np.zeros(len(bars))
    pos = 0.0
    for i in range(len(bars)):
        s = size[i]
        if not np.isfinite(s) or stress[i]:
            pos = 0.0
        elif pos == 0.0 or abs(s - pos) > BAND:
            pos = float(s)
        out[i] = pos

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
