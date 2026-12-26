import numpy as np
import pandas as pd

RISK_TARGET = 0.30   # annualised volatility that earns a full position
VOL_DAYS = 63        # one quarter
TREND_DAYS = 150     # market trend average
CUT = 0.5            # a weak market keeps this share of the position
STEPS = 4            # position sizes move in quarters to limit turnover


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Base position: hold, but smaller in volatile names.
    vol = bars["close"].pct_change().rolling(VOL_DAYS).std() * np.sqrt(252)
    size = (RISK_TARGET / vol).clip(upper=1.0)
    size = (size * STEPS).round() / STEPS
    size = size.fillna(CUT)

    # Warning: the market is below its trend.
    mkt = bars["mkt_close"]
    weak_market = mkt < mkt.rolling(TREND_DAYS).mean()

    signal = size.where(~weak_market, size * CUT)
    return signal.fillna(0.0).clip(0.0, 1.0)
