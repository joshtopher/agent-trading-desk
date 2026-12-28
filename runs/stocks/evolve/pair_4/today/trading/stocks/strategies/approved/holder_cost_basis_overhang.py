import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: that rare entries after a selloff earn enough after costs.
    # This stays broadly invested and only tilts size slowly.
    close = bars["close"].astype(float)
    typical = (bars["high"] + bars["low"] + bars["close"]).astype(float) / 3.0
    volume = bars["volume"].astype(float)

    # Estimated average purchase price of current holders: heavy-volume days
    # replace more of the old cost basis. Built forward in time only.
    usual_volume = volume.rolling(126, min_periods=20).mean()
    turnover = (0.01 * volume / usual_volume.replace(0.0, np.nan)).clip(0.0, 0.08)
    turnover = turnover.fillna(0.01).to_numpy()

    prices = typical.to_numpy()
    basis = np.empty(len(bars))
    reference = np.nan
    for i in range(len(bars)):
        # Compare today's close with the basis formed before today.
        basis[i] = reference
        if np.isfinite(prices[i]):
            if np.isfinite(reference):
                reference += turnover[i] * (prices[i] - reference)
            else:
                reference = prices[i]
    basis = pd.Series(basis, index=bars.index)

    # Unrealised gain of the typical holder, in units of the stock's own risk.
    daily_vol = close.pct_change().rolling(126, min_periods=60).std()
    cushion = (close / basis - 1.0) / (daily_vol.replace(0.0, np.nan) * math.sqrt(126))
    cushion = cushion.rolling(5, min_periods=1).mean()

    stock_size = (0.6 + 0.6 * cushion).clip(0.15, 1.0)
    # Neutral size until there is enough history to estimate the basis.
    stock_size[np.arange(len(bars)) < 126] = 0.6
    stock_size = stock_size.fillna(0.6)

    # Overall risk control: smaller when the market is unusually turbulent
    # or below its long average.
    market = bars["mkt_close"].astype(float)
    market_vol = market.pct_change().rolling(21, min_periods=10).std()
    normal_vol = market_vol.rolling(504, min_periods=60).median()
    calm = (normal_vol / market_vol.replace(0.0, np.nan)).clip(0.35, 1.0).fillna(0.7)
    weak = market < market.rolling(200, min_periods=60).mean()
    market_size = calm * np.where(weak, 0.75, 1.0)

    target = (stock_size * market_size).clip(0.0, 1.0).to_numpy()

    # Trade only on material changes to keep costs low.
    position = np.zeros(len(bars))
    held = 0.0
    for i in range(len(bars)):
        if abs(target[i] - held) >= 0.2:
            held = round(float(target[i]) * 5.0) / 5.0
        position[i] = held

    return pd.Series(position, index=bars.index).clip(0.0, 1.0)
