import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    market = bars["mkt_close"].astype(float).ffill()

    # Where the stock/market line sits inside its own trailing one-year range
    # (0 = at the low, 1 = at the high). Uses only past and current rows.
    line = np.log(close / market)
    high = line.rolling(252, min_periods=126).max()
    low = line.rolling(252, min_periods=126).min()
    width = high - low
    location = (line - low) / width.where(width > 1e-9)
    # Neutral when there is no history yet, or for the market itself.
    location = location.fillna(0.5).clip(0.0, 1.0)
    location = location.rolling(10, min_periods=1).mean()

    # Every stock keeps a base holding; relative strength adds to it.
    tilt = 0.25 + 0.75 * location

    # Size down volatile names so no single stock dominates the risk.
    returns = close.pct_change()
    vol = returns.rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.25 / vol.where(vol > 1e-9)).clip(upper=1.0)

    # Mild trim while the market is below its long average.
    average = market.rolling(200, min_periods=100).mean()
    brake = pd.Series(np.where(market < average, 0.6, 1.0), index=bars.index)

    target = (tilt * size * brake).fillna(0.0)

    # Coarse steps with a dead band, to limit churn and trading costs.
    held = np.zeros(len(target))
    current = 0.0
    for i, value in enumerate(target.to_numpy()):
        if abs(value - current) >= 0.1 or value == 0.0:
            current = round(value * 20.0) / 20.0
        held[i] = current

    return pd.Series(held, index=bars.index).clip(0.0, 1.0)
