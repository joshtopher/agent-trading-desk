"""trend_hysteresis_vol_tier: Hold long while price stays above its 200d SMA, using a 1% band for entry/exit so whipsaw trades stay rare. Size down to half in high-vol regimes (20d vol above 25% annualized) to cut drawdowns and lift Sharpe."""

import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    sma = close.rolling(200).mean()
    ret = close.pct_change()
    vol = ret.rolling(20).std() * (252 ** 0.5)

    upper = sma * 1.01
    lower = sma * 0.99

    state = []
    on = False
    for c, u, l in zip(close.values, upper.values, lower.values):
        if pd.isna(u):
            on = False
        elif not on and c > u:
            on = True
        elif on and c < l:
            on = False
        state.append(1.0 if on else 0.0)
    trend = pd.Series(state, index=close.index)

    size = pd.Series(1.0, index=close.index)
    size[vol > 0.25] = 0.5
    size[vol.isna()] = 0.0

    sig = (trend * size).clip(0.0, 1.0)
    return sig.fillna(0.0)
