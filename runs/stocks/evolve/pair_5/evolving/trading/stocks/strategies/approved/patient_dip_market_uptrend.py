import numpy as np
import pandas as pd

VOL_DAYS = 60
DIP_DAYS = 3
DIP_Z = -1.2
HOLD_DAYS = 10
MKT_DAYS = 200


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Volatility measured before the dip, so the drop does not inflate its own yardstick
    vol = close.pct_change().rolling(VOL_DAYS).std().shift(DIP_DAYS)
    z = (close / close.shift(DIP_DAYS) - 1.0) / (vol * np.sqrt(DIP_DAYS))

    entry = z < DIP_Z

    # Stay long for HOLD_DAYS after the latest qualifying dip
    position = entry.astype(float).rolling(HOLD_DAYS, min_periods=1).max()

    # Hold cash whenever the market itself is in a downtrend, including open trades
    mkt = bars["mkt_close"]
    uptrend = mkt > mkt.rolling(MKT_DAYS).mean()
    position = position.where(uptrend, 0.0)

    return position.fillna(0.0).clip(0.0, 1.0)
