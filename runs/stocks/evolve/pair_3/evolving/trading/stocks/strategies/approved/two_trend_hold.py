import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Half the position depends on the stock's own trend and half on the
    # market's trend. Both use one 200-day window and only past data.
    window = 200

    close = bars["close"]
    market = bars["mkt_close"]

    stock_up = close > close.rolling(window, min_periods=100).mean()
    market_up = market > market.rolling(window, min_periods=100).mean()

    signal = 0.5 * stock_up.astype(float) + 0.5 * market_up.astype(float)
    return signal.fillna(0.0).clip(0.0, 1.0)
