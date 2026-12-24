"""ten_day_low_calm_uptrend: In calm uptrends (50d>200d SMA, 20d vol below its 1y 80th pct), a 10-day-low close is a pullback, not a trend break.
Buy it; exit on first close above prior day's high or after 7 days. Skipping high-vol regimes avoids crash drawdowns."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]

    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    uptrend = (sma50 > sma200) & (close > sma200)

    # Realized vol regime: skip entries when 20d vol is in top 20% of trailing year.
    vol20 = np.log(close).diff().rolling(20).std()
    vol_cut = vol20.rolling(252).quantile(0.8)
    calm = vol20 < vol_cut

    ten_low = close <= close.rolling(10).min()
    entry = (uptrend & calm & ten_low).fillna(False).to_numpy()

    exit_up = (close > high.shift(1)).fillna(False).to_numpy()

    pos = np.zeros(len(close))
    held = 0
    in_pos = False
    for i in range(len(close)):
        if in_pos:
            held += 1
            if exit_up[i] or held >= 7:
                in_pos = False
        if not in_pos and entry[i]:
            in_pos = True
            held = 0
        pos[i] = 1.0 if in_pos else 0.0

    return pd.Series(pos, index=bars.index)
