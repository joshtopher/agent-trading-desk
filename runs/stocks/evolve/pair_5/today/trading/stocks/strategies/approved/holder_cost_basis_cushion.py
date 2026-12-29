import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    typical = (bars["high"] + bars["low"] + bars["close"]).astype(float) / 3.0
    volume = bars["volume"].astype(float).fillna(0.0)

    # Share of recent trading done today: a proxy for how many holders reset their cost.
    total = volume.rolling(126, min_periods=20).sum()
    turnover = (2.0 * volume / total.replace(0.0, np.nan)).clip(0.0, 0.2).fillna(0.0)

    prices = typical.to_numpy()
    weights = turnover.to_numpy()
    cost = np.full(len(prices), np.nan)
    ref = np.nan
    for i in range(len(prices)):
        if not np.isfinite(ref):
            ref = prices[i]
        elif np.isfinite(prices[i]):
            ref += weights[i] * (prices[i] - ref)
        cost[i] = ref
    cost = pd.Series(cost, index=bars.index)

    daily_vol = close.pct_change().rolling(63, min_periods=63).std()

    # Holders' average gain, measured in units of a typical one-month move.
    cushion = (close / cost - 1.0) / (daily_vol * np.sqrt(21)).replace(0.0, np.nan)
    conviction = (0.25 + 0.75 * cushion).clip(0.0, 1.0)

    # Smaller positions in wild names, so each carries similar risk.
    size = (0.016 / daily_vol.replace(0.0, np.nan)).clip(upper=1.0)

    target = (conviction * size).rolling(5, min_periods=1).mean()
    target = (target * 5.0).round() / 5.0
    return target.fillna(0.0).clip(0.0, 1.0)
