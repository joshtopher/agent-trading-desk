import numpy as np
import pandas as pd
import math


def _banded_state(value, ref, band):
    """1 once value rises above ref*(1+band), 0 once it falls below ref*(1-band).
    Between the two levels the previous state is kept. Uses past rows only."""
    raw = pd.Series(np.nan, index=value.index)
    raw[value > ref * (1.0 + band)] = 1.0
    raw[value < ref * (1.0 - band)] = 0.0
    return raw.ffill().fillna(0.0)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float).ffill()

    # Two trend measures at different speeds
    slow_ref = close.rolling(150, min_periods=100).mean()
    slow = _banded_state(close, slow_ref, 0.02)

    fast_line = close.ewm(span=30, adjust=False, min_periods=30).mean()
    base_line = close.ewm(span=100, adjust=False, min_periods=100).mean()
    medium = _banded_state(fast_line, base_line, 0.01)

    trend = 0.5 * slow + 0.5 * medium

    # Size by the stock's own recent volatility
    ret = close.pct_change()
    vol = ret.rolling(42, min_periods=30).std() * math.sqrt(252)
    size = (0.25 / vol.replace(0.0, np.nan)).clip(upper=1.0).fillna(0.0)

    # Market regime: half exposure when SPY is below its long trend
    mkt_ref = mkt.rolling(200, min_periods=100).mean()
    mkt_up = _banded_state(mkt, mkt_ref, 0.01)
    regime = 0.5 + 0.5 * mkt_up

    target = (trend * size * regime).fillna(0.0).clip(0.0, 1.0).to_numpy()

    # Trade only on meaningful changes (or a full exit) to limit costs
    pos = np.zeros(len(target))
    held = 0.0
    for i, t in enumerate(target):
        if t <= 0.0:
            held = 0.0
        elif held == 0.0 or abs(t - held) >= 0.15:
            held = float(t)
        pos[i] = held

    return pd.Series(pos, index=bars.index)
