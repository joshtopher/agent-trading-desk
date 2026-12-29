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

    # The market trend only decides whether a new dip may be bought
    tide_up = market > market.rolling(TREND_DAYS).mean()
    entry = ((z < DIP_Z) & tide_up).astype(float)

    # Hold for HOLD_DAYS after the latest qualifying dip
    position = entry.rolling(HOLD_DAYS, min_periods=1).max()

    return position.fillna(0.0).clip(0.0, 1.0)
