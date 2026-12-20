"""turn_of_month_uptrend: Turn-of-month inflows (pensions, payroll, rebalancing) lift equities around month end. Hold from about the 27th to the 3rd, only while close is above its 200d SMA; stay flat otherwise."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    idx = pd.to_datetime(bars.index)
    dom = pd.Series(idx.day, index=bars.index)
    in_window = (dom >= 27) | (dom <= 3)
    uptrend = close > close.rolling(200).mean()
    sig = (in_window & uptrend).astype(float)
    return sig.fillna(0.0)
