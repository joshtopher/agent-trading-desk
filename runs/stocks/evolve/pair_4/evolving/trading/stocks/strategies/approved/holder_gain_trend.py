import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Trend following around the holders' estimated cost basis.

    The cost basis is a volume-weighted reference price: each day, the share of
    stock assumed to change hands is that day's volume relative to the last
    126 days of volume, and those shares take that day's price as their cost.
    Only data up to and including day t is used for the position on day t.

    Shared premise of the last rejected ideas that is dropped here: that staying
    broadly invested, whatever the stock or market is doing, is safe enough.
    """
    close = bars["close"]
    typical = (bars["high"] + bars["low"] + close) / 3.0
    volume = bars["volume"].fillna(0.0).clip(lower=0.0)

    # Estimated daily turnover of the holder base (causal).
    total = volume.rolling(126, min_periods=20).sum()
    turnover = (volume / total.replace(0.0, np.nan)).fillna(0.0).clip(0.0, 0.10)

    price_values = typical.ffill().to_numpy(dtype=float)
    turn_values = turnover.to_numpy(dtype=float)
    cost = np.full(len(bars), np.nan)
    ref = np.nan
    for i in range(len(bars)):
        p = price_values[i]
        if not np.isnan(p):
            if np.isnan(ref):
                ref = p
            else:
                ref = turn_values[i] * p + (1.0 - turn_values[i]) * ref
        cost[i] = ref
    cost = pd.Series(cost, index=bars.index)

    daily_vol = close.pct_change().rolling(42, min_periods=30).std()

    # Unrealised gain of the typical holder, in units of a quarter's usual swing.
    gain = (close / cost - 1.0) / (daily_vol * np.sqrt(63)).replace(0.0, np.nan)

    # Enter on a clear gain, leave once the typical holder is back at cost.
    gain_values = gain.to_numpy(dtype=float)
    held = np.zeros(len(bars))
    on = False
    for i in range(len(bars)):
        g = gain_values[i]
        if np.isnan(g):
            on = False
        elif not on and g > 0.5:
            on = True
        elif on and g < 0.0:
            on = False
        held[i] = 1.0 if on else 0.0
    held = pd.Series(held, index=bars.index)

    # Market state with a 1% band around the 150-day average to avoid flip-flops.
    mkt = bars["mkt_close"].ffill()
    ratio = (mkt / mkt.rolling(150, min_periods=60).mean()).to_numpy(dtype=float)
    market = np.full(len(bars), 0.6)
    state = 0.6
    for i in range(len(bars)):
        r = ratio[i]
        if not np.isnan(r):
            if r > 1.01:
                state = 1.0
            elif r < 0.99:
                state = 0.2
        market[i] = state
    market = pd.Series(market, index=bars.index)

    # Smaller positions in jumpy stocks, in coarse steps to limit turnover.
    size = (0.015 / daily_vol.replace(0.0, np.nan)).clip(upper=1.0)
    size = (size * 4.0).round() / 4.0

    signal = held * size * market
    return signal.fillna(0.0).clip(0.0, 1.0)
