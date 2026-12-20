"""volume_capitulation_reversal: In long-term uptrends (close > 200d SMA), a sharp down day (return < -1 sd of 20d returns) on heavy volume (>1.5x 50d median) is forced selling that tends to reverse.
Buy at that close; exit on close above 5d SMA or after 5 days. A volume trigger, not a price-only dip rule; short holds cap drawdown."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"]

    ret = close.pct_change()
    sd20 = ret.rolling(20).std()
    sma200 = close.rolling(200).mean()
    sma5 = close.rolling(5).mean()
    vol_med50 = volume.rolling(50).median()

    # All inputs use bars up to and including day t only.
    entry = (
        (close > sma200)
        & (ret < -sd20)
        & (volume > 1.5 * vol_med50)
    ).fillna(False).to_numpy()
    exit_up = (close > sma5).fillna(False).to_numpy()

    pos = np.zeros(len(close))
    held = 0
    in_pos = False
    for i in range(len(close)):
        if in_pos:
            held += 1
            if exit_up[i] or held >= 5:
                in_pos = False
        if not in_pos and entry[i]:
            in_pos = True
            held = 0
        pos[i] = 1.0 if in_pos else 0.0

    return pd.Series(pos, index=bars.index)
