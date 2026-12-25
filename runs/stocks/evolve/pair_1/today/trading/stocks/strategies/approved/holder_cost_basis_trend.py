import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped assumption: that short, sparse entry windows earn enough after costs.
    # This stays broadly invested and changes size slowly instead.
    close = bars["close"].astype(float)
    typical = (bars["high"] + bars["low"] + close).astype(float) / 3.0
    volume = bars["volume"].astype(float).fillna(0.0)

    # Estimated average purchase price of current holders: each day, the share
    # of recent volume traded today replaces that share of the old cost basis.
    recent = volume.rolling(100, min_periods=1).sum()
    turnover = (volume / recent.where(recent > 0)).fillna(0.0).clip(0.0, 0.10)

    prices = typical.ffill().to_numpy()
    weights = turnover.to_numpy()
    basis = np.empty(len(bars))
    ref = np.nan
    for i in range(len(bars)):
        if np.isnan(ref):
            ref = prices[i]
        elif not np.isnan(prices[i]):
            ref += weights[i] * (prices[i] - ref)
        basis[i] = ref
    basis = pd.Series(basis, index=bars.index)

    daily_vol = close.pct_change().rolling(42, min_periods=21).std()

    # Unrealised gain of the typical holder, in units of the stock's own
    # quarterly volatility, so calm and wild names are comparable.
    overhang = (close / basis - 1.0) / (daily_vol * np.sqrt(63)).where(daily_vol > 0)
    tilt = (0.45 + 0.8 * overhang).clip(0.0, 1.0)
    base = 0.2 + 0.8 * tilt

    size = (0.016 / daily_vol.where(daily_vol > 0)).clip(upper=1.0)

    market = bars["mkt_close"].astype(float).ffill()
    long_avg = market.rolling(200, min_periods=100).mean()
    regime = pd.Series(1.0, index=bars.index).mask(market < long_avg, 0.6)

    target = (base * size * regime).fillna(0.0)
    target = target.ewm(span=5, adjust=False).mean()
    # Coarse steps avoid paying costs for tiny adjustments.
    target = (target * 8).round() / 8
    return target.clip(0.0, 1.0)
