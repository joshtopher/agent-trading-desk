import numpy as np
import pandas as pd

VOL_DAYS = 60
DIP_DAYS = 3
DIP_Z = -1.0
TREND_DAYS = 200
HOLD_DAYS = 10


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    market = bars["mkt_close"]

    # Volatility measured before the dip, so the drop does not inflate its own yardstick
    vol = close.pct_change().rolling(VOL_DAYS).std().shift(DIP_DAYS)
    z = (close / close.shift(DIP_DAYS) - 1.0) / (vol * np.sqrt(DIP_DAYS))
    dip = (z < DIP_Z).astype(float)

    # Want the rebound for HOLD_DAYS after the latest dip
    recent_dip = dip.rolling(HOLD_DAYS, min_periods=1).max()

    # Own it only while the market tide is up; leave when it turns
    tide_up = market > market.rolling(TREND_DAYS).mean()

    position = recent_dip * tide_up.astype(float)

    return position.fillna(0.0).clip(0.0, 1.0)
