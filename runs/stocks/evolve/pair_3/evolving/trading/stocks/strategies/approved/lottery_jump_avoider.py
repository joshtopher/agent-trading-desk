import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Typical daily move of this stock over the past year (slow baseline).
    base_vol = ret.rolling(252, min_periods=63).std()

    # "Lottery" measure: average of the three biggest up days in the last month.
    top3 = ret.rolling(21, min_periods=21).apply(
        lambda x: np.sort(x)[-3:].mean(), raw=True
    )
    jackpot = top3 / base_vol

    # Overnight froth: unusually large cumulative opening gaps over the month.
    gap = np.log(bars["open"] / close.shift(1))
    froth = gap.rolling(21, min_periods=21).sum() / (base_vol * np.sqrt(21))

    # Hysteresis: enter the lottery state at a high reading, leave at a lower one.
    state = pd.Series(np.nan, index=bars.index)
    state[(jackpot > 2.7) | (froth > 1.6)] = 1.0
    state[(jackpot < 2.1) & (froth < 0.8)] = 0.0
    state = state.ffill().fillna(0.0)

    # Stocks whose up days are large in absolute terms get less capital.
    size = (0.032 / top3).clip(lower=0.35, upper=1.0).fillna(0.5)
    size = size * (1.0 - 0.7 * state)

    # Mild market brake, with a band around the 150-day average.
    mkt = bars["mkt_close"]
    ratio = mkt / mkt.rolling(150, min_periods=60).mean()
    weak = pd.Series(np.nan, index=bars.index)
    weak[ratio < 0.98] = 1.0
    weak[ratio > 1.01] = 0.0
    weak = weak.ffill().fillna(0.0)
    size = size * (1.0 - 0.5 * weak)

    # Only trade when the target moves enough to be worth the cost.
    values = size.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, target in enumerate(values):
        if abs(target - held) >= 0.15:
            held = round(float(target), 1)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
