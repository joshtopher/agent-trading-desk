"""panic_spike_first_up_day: In uptrends (close > 200d SMA), a volatility spike (5d vol > 1.8x 60d vol) is panic selling that fades. Buy the first up close after the spike and hold 5 days, giving low exposure."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    vol5 = ret.rolling(5).std()
    vol60 = ret.rolling(60).std()
    sma200 = close.rolling(200).mean()

    spike = (vol5 > 1.8 * vol60).astype(float)
    recent_spike = spike.rolling(3).max() > 0
    uptrend = close > sma200
    up_day = ret > 0

    entry = (recent_spike & uptrend & up_day).astype(float)
    # hold for 5 days including the entry signal day
    pos = entry.rolling(5, min_periods=1).max()
    # leave out of market if trend breaks
    pos = pos.where(uptrend, 0.0).fillna(0.0)
    return pos.clip(0.0, 1.0)
