import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Trend following around the holders' volume-weighted cost basis.

    Assumption dropped from recent rejections: that a position should be
    opened or kept on weakness or quietness. Here a stock is held only while
    buyers of the past half year are, on average, in profit and paying more.
    Every input is a trailing window, so no future rows are used.
    """
    close = bars["close"].astype(float)
    typical = (bars["high"] + bars["low"] + bars["close"]).astype(float) / 3.0
    volume = bars["volume"].astype(float).clip(lower=0)

    # Volume-weighted average price paid over about six months
    traded_value = (typical * volume).rolling(126, min_periods=100).sum()
    traded_volume = volume.rolling(126, min_periods=100).sum()
    basis = traded_value / traded_volume.replace(0, np.nan)

    returns = close.pct_change()
    daily_vol = returns.rolling(63, min_periods=40).std()

    # Distance from the cost basis in units of the stock's own weekly noise
    gap = (close / basis - 1.0) / (daily_vol * np.sqrt(5)).replace(0, np.nan)
    rising = basis > basis.shift(21)

    # Hysteresis: enter clearly above a rising basis, leave clearly below it
    state = np.zeros(len(bars))
    holding = False
    gap_values = gap.to_numpy()
    rising_values = rising.to_numpy()
    for i in range(len(bars)):
        g = gap_values[i]
        if np.isnan(g):
            holding = False
        elif not holding and g > 0.5 and rising_values[i]:
            holding = True
        elif holding and g < -0.75:
            holding = False
        state[i] = 1.0 if holding else 0.0

    # Risk sizing: the stock's own volatility, then market turbulence
    stock_size = (0.25 / (daily_vol * np.sqrt(252))).clip(upper=1.0)
    market_vol = bars["mkt_close"].astype(float).pct_change().rolling(20, min_periods=15).std() * np.sqrt(252)
    market_size = (0.17 / market_vol).clip(lower=0.35, upper=1.0)

    size = (stock_size * market_size).fillna(0.0)
    # Coarse steps avoid paying costs for tiny daily resizing
    size = (size * 5).round() / 5

    signal = pd.Series(state, index=bars.index) * size
    return signal.fillna(0.0).clip(0.0, 1.0)
