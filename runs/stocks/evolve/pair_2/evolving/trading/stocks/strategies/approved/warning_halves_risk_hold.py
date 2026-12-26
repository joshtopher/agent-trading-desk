import numpy as np
import pandas as pd

RISK_TARGET = 0.30   # annualised volatility that earns a full position
VOL_DAYS = 63        # one quarter
TREND_DAYS = 150     # market trend average
CUT = 0.5            # each warning keeps this share of the position
STEPS = 4            # position sizes move in quarters to limit turnover


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    none = pd.Series(0.0, index=bars.index)
    buys = bars.get("sig_congress_buys_30d", none).fillna(0.0)
    sells = bars.get("sig_congress_sells_30d", none).fillna(0.0)

    # Base position: hold, but smaller in volatile names.
    vol = bars["close"].pct_change().rolling(VOL_DAYS).std() * np.sqrt(252)
    size = (RISK_TARGET / vol).clip(upper=1.0)
    size = (size * STEPS).round() / STEPS
    size = size.fillna(CUT)

    # Warning 1: the market is below its trend.
    mkt = bars["mkt_close"]
    weak_market = mkt < mkt.rolling(TREND_DAYS).mean()

    # Warning 2: Congress is selling this stock more than buying it.
    net_selling = sells > buys

    signal = size.where(~weak_market, size * CUT)
    signal = signal.where(~net_selling, signal * CUT)
    return signal.fillna(0.0).clip(0.0, 1.0)
