import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    typical = (bars["high"] + bars["low"] + bars["close"]).astype(float) / 3.0
    volume = bars["volume"].astype(float)

    # Share of the holder base assumed to change hands each day: heavy-volume
    # days move the estimated cost basis more. Average turnover is about six months.
    avg_volume = volume.rolling(252, min_periods=20).mean()
    rel_volume = (volume / avg_volume.replace(0.0, np.nan)).fillna(1.0)
    weight = (rel_volume / 126.0).clip(0.0, 0.10)

    prices = typical.ffill().to_numpy()
    weights = weight.to_numpy()
    basis = np.full(len(bars), np.nan)
    ref = np.nan
    for i in range(len(bars)):
        if np.isnan(ref):
            ref = prices[i]
        elif not np.isnan(prices[i]):
            ref += weights[i] * (prices[i] - ref)
        basis[i] = ref
    basis = pd.Series(basis, index=bars.index)

    daily = close.pct_change()
    vol = daily.rolling(63, min_periods=20).std() * math.sqrt(252.0)
    vol = vol.clip(lower=0.10)

    # Typical holder's unrealised gain, in units of the stock's own volatility
    gain = (close / basis - 1.0) / vol
    dial = 0.5 + 0.5 * np.tanh(2.0 * gain)
    # Neutral until there is enough history for the cost basis to mean something
    dial[np.arange(len(bars)) < 126] = 0.5
    dial = dial.fillna(0.5)

    base = 0.20 + 0.70 * dial

    vol_scale = (0.28 / vol).clip(0.35, 1.0).fillna(0.5)

    mkt = bars["mkt_close"].astype(float)
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    mkt_scale = pd.Series(np.where(mkt < mkt_avg, 0.65, 1.0), index=bars.index)

    target = (base * vol_scale * mkt_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to limit costs
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i in range(len(values)):
        if abs(values[i] - held) >= 0.10:
            held = values[i]
        out[i] = held

    return pd.Series(out, index=bars.index)
