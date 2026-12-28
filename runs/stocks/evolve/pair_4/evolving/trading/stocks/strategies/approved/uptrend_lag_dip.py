import numpy as np
import pandas as pd

TREND_DAYS = 200   # long-term trend average, also the window for normal noise
DIP_DAYS = 5       # length of the dip
DIP_SIZE = 1.0     # how unusual the lag must be, in noise units
HOLD_DAYS = 20     # days at full size after the latest dip
BASE = 0.5         # position in an uptrend with no recent dip


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Daily move relative to the market
    excess = close.pct_change() - bars["mkt_close"].pct_change()

    # The floor ignores rounding noise when the symbol is the market itself
    noise = excess.rolling(TREND_DAYS).std()
    noise = noise.where(noise > 1e-8)
    lag = excess.rolling(DIP_DAYS).sum() / (noise * np.sqrt(DIP_DAYS))

    uptrend = close > close.rolling(TREND_DAYS).mean()
    dip = (uptrend & (lag < -DIP_SIZE)).astype(float)
    recent_dip = dip.rolling(HOLD_DAYS, min_periods=1).max() > 0

    position = pd.Series(0.0, index=bars.index)
    position[uptrend] = BASE
    # A dip trade runs its full holding time, even if the trend line is lost
    position[recent_dip] = 1.0
    return position
