"""quiet_volume_pullback: In uptrends (close > 200d SMA), a 4-day pullback of 1.5%+ on drying-up volume (3d avg volume < 0.85x 50d avg) is sellers fading without conviction, so it tends to resume up.
Buy that close; exit on first close above the prior day's high or after 6 days."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    vol = bars["volume"].astype(float)

    sma200 = close.rolling(200).mean()
    ret4 = close / close.shift(4) - 1.0
    vol3 = vol.rolling(3).mean()
    vol50 = vol.rolling(50).mean()

    entry = (
        (close > sma200)
        & (ret4 < -0.015)
        & (vol3 < 0.85 * vol50)
    ).fillna(False).values
    exit_up = (close > high.shift(1)).fillna(False).values
    uptrend = (close > sma200).fillna(False).values

    n = len(close)
    sig = [0.0] * n
    holding = False
    days = 0
    for i in range(n):
        if holding:
            days += 1
            if exit_up[i] or days >= 6 or not uptrend[i]:
                holding = False
                days = 0
        if not holding and entry[i]:
            holding = True
            days = 0
        sig[i] = 1.0 if holding else 0.0
    return pd.Series(sig, index=bars.index, dtype=float)
