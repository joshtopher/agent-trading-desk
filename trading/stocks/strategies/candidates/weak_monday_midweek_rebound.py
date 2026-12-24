"""weak_monday_midweek_rebound: In uptrends (close > 200d SMA), a down Monday close tends to be followed by a rebound through midweek as weekend-news overreaction fades.
Buy the Monday close, hold through Tuesday's close, then exit; exposure is small and holds are two days at most."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    uptrend = (close > sma200)

    dow = pd.Series(bars.index.dayofweek, index=bars.index)
    down_day = close.pct_change() < 0

    # Monday entry: down Monday close in an uptrend
    entry = (dow == 0) & down_day & uptrend
    # Hold through Tuesday close (signal on Tuesday carries Tue->Wed return)
    held = entry.shift(1, fill_value=False) & (dow == 1)

    sig = (entry | held).astype(float)
    return sig.fillna(0.0)
