"""gap_down_uptrend_reversal: In uptrends (close > 200d SMA), a gap open below the prior low that still closes under the prior close is forced selling that usually gets bought back.
Buy that close; exit on first close above prior day's high or after 5 days. Rare, short holds keep drawdown low."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    o = bars["open"].astype(float)
    h = bars["high"].astype(float)
    l = bars["low"].astype(float)
    c = bars["close"].astype(float)

    sma200 = c.rolling(200, min_periods=200).mean()
    prev_low = l.shift(1)
    prev_close = c.shift(1)
    prev_high = h.shift(1)

    # Entry: gap below prior low, no recovery past prior close, long-term uptrend. All data <= t.
    entry = (o < prev_low) & (c < prev_close) & (c > sma200)
    entry = entry.fillna(False).to_numpy()
    exit_up = (c > prev_high).fillna(False).to_numpy()

    n = len(c)
    pos = np.zeros(n)
    held = 0
    in_pos = False
    for i in range(n):
        if in_pos:
            held += 1
            if exit_up[i] or held >= 5:
                in_pos = False
                held = 0
        if not in_pos and entry[i]:
            in_pos = True
            held = 0
        pos[i] = 1.0 if in_pos else 0.0

    return pd.Series(pos, index=bars.index)
