import numpy as np
import pandas as pd

SHORT = 20        # market volatility window
LONG = 200        # trend, stock volatility and "normal" market volatility window
TARGET_VOL = 0.25 # annualised volatility that earns a full position
CALM_ZERO = 2.0   # flat when market volatility is this multiple of normal
STEPS = 4         # position increments, to limit small trades


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    half = LONG // 2

    # Market calm: full size at or below normal volatility, fading to flat.
    mkt_vol = bars["mkt_close"].pct_change().rolling(SHORT).std()
    mkt_norm = mkt_vol.rolling(LONG, min_periods=half).median()
    calm = (CALM_ZERO - mkt_vol / mkt_norm).clip(0.0, 1.0)

    # Slow inverse-volatility size.
    stock_vol = close.pct_change().rolling(LONG, min_periods=half).std() * np.sqrt(252)
    size = (TARGET_VOL / stock_vol).clip(upper=1.0)

    # Long-trend gate.
    trend = (close > close.rolling(LONG, min_periods=half).mean()).astype(float)

    position = (size * calm * trend * STEPS).round() / STEPS

    return position.fillna(0.0).clip(0.0, 1.0)
