"""vol_scaled_weekly_drop_reversal: In uptrends (close > 200d SMA), a 5-day drop of more than 1.5 sigma (scaled by the stock's own 60d daily vol) is an overreaction that tends to retrace within about two weeks.
Buy at that close. Exit once the 5-day return turns positive, on a close below the 200d SMA, or after 10 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    ret1 = close.pct_change()
    ret5 = close / close.shift(5) - 1.0
    vol60 = ret1.rolling(60).std()
    z5 = ret5 / (vol60 * np.sqrt(5.0))
    sma200 = close.rolling(200).mean()

    # All inputs use bars up to and including day t only.
    entry = (close > sma200) & (z5 < -1.5)

    pos = np.zeros(len(close))
    in_trade = False
    held = 0
    z = z5.to_numpy()
    c = close.to_numpy()
    s = sma200.to_numpy()
    r5 = ret5.to_numpy()
    e = entry.to_numpy()

    for i in range(len(close)):
        if in_trade:
            held += 1
            if (r5[i] > 0) or (c[i] < s[i]) or held >= 10:
                in_trade = False
                held = 0
        if not in_trade and e[i] and not np.isnan(z[i]):
            in_trade = True
            held = 0
        pos[i] = 1.0 if in_trade else 0.0

    return pd.Series(pos, index=bars.index)
