import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"].ffill()

    # Risk sizing: volatile names get smaller positions.
    vol = close.pct_change().rolling(60).std()
    size = (0.01 / vol).clip(upper=1.0)

    # Slow downtrend: halve exposure while SPY is below its 200-day average.
    weak = mkt < mkt.rolling(200).mean()
    target = size.where(~weak, size * 0.5)

    # Quarter steps keep small volatility drift from causing trades.
    target = (target * 4.0).round() / 4.0
    return target.fillna(0.0).clip(0.0, 1.0)
