import numpy as np
import pandas as pd

MKT_SPAN = 20        # days, market volatility estimate
MKT_TARGET = 0.15    # annualised market volatility for full exposure
OWN_WINDOW = 126     # days, stock volatility estimate
OWN_TARGET = 0.35    # annualised stock volatility for full exposure
BAND = 0.2           # minimum change in target before trading


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    annual = np.sqrt(252)

    # Trim all positions when the market is turbulent.
    mkt_ret = bars["mkt_close"].pct_change()
    mkt_vol = mkt_ret.ewm(span=MKT_SPAN, min_periods=MKT_SPAN).std() * annual
    market = (MKT_TARGET / mkt_vol).clip(upper=1.0)

    # Slow cap for structurally wild names.
    ret = bars["close"].pct_change()
    own_vol = ret.rolling(OWN_WINDOW, min_periods=MKT_SPAN).std() * annual
    cap = (OWN_TARGET / own_vol).clip(upper=1.0)

    # Flat until both estimates exist.
    raw = (market * cap).fillna(0.0).clip(0.0, 1.0)

    # Trade only on material changes, to limit costs.
    out = np.zeros(len(raw))
    held = 0.0
    for i, target in enumerate(raw.to_numpy()):
        if abs(target - held) >= BAND:
            held = target
        out[i] = held
    return pd.Series(out, index=bars.index)
