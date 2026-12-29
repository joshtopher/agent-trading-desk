import numpy as np
import pandas as pd

BASIS_DAYS = 126    # about six months of holders
SLOPE_DAYS = 21     # the basis must be higher than a month ago
BAND = 0.5          # entry/exit distance, in weekly volatility units
TARGET_VOL = 0.25   # annualised volatility at which size is full
SIZE_STEPS = 5      # coarse sizing to limit trading costs


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Trend following around the holders' volume-weighted cost basis.

    A stock is held only while buyers of the past half year are, on average,
    in profit and paying more. Position size depends only on the stock's own
    volatility. Every input is a trailing window.
    """
    close = bars["close"].astype(float)
    typical = (bars["high"] + bars["low"] + bars["close"]).astype(float) / 3.0
    volume = bars["volume"].astype(float).clip(lower=0)

    half = BASIS_DAYS // 2
    traded_value = (typical * volume).rolling(BASIS_DAYS, min_periods=half).sum()
    traded_volume = volume.rolling(BASIS_DAYS, min_periods=half).sum()
    basis = traded_value / traded_volume.replace(0, np.nan)

    daily_vol = close.pct_change().rolling(half, min_periods=half).std()

    # Distance from the cost basis in units of the stock's own weekly noise
    weekly_vol = (daily_vol * np.sqrt(5)).replace(0, np.nan)
    gap = (close / basis - 1.0) / weekly_vol
    rising = basis > basis.shift(SLOPE_DAYS)

    # Hysteresis: enter clearly above a rising basis, leave clearly below it
    state = np.zeros(len(bars))
    holding = False
    gap_values = gap.to_numpy()
    rising_values = rising.to_numpy()
    for i in range(len(bars)):
        g = gap_values[i]
        if np.isnan(g):
            holding = False
        elif not holding and g > BAND and rising_values[i]:
            holding = True
        elif holding and g < -BAND:
            holding = False
        state[i] = 1.0 if holding else 0.0

    # Risk sizing from the stock's own volatility only
    size = (TARGET_VOL / (daily_vol * np.sqrt(252))).clip(upper=1.0)
    size = (size.fillna(0.0) * SIZE_STEPS).round() / SIZE_STEPS

    signal = pd.Series(state, index=bars.index) * size
    return signal.fillna(0.0).clip(0.0, 1.0)
