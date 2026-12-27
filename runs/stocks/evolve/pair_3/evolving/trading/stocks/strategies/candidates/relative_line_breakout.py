import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    market = bars["mkt_close"]

    # Relative-strength line: the stock priced in units of the market
    ratio = close / market
    ratio_high = ratio.rolling(63).max().shift(1)
    ratio_low = ratio.rolling(42).min().shift(1)

    trend = close.rolling(150).mean()

    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = true_range.rolling(21).mean()

    # Volatility-scaled size
    vol = close.pct_change().rolling(42).std() * np.sqrt(252)
    size = (0.22 / vol).clip(upper=1.0)

    # Smaller positions when the market is weak or turbulent
    mkt_trend = market.rolling(200).mean()
    mkt_vol = market.pct_change().rolling(21).std() * np.sqrt(252)
    regime = pd.Series(1.0, index=bars.index)
    regime[market < mkt_trend] = 0.5
    regime[mkt_vol > 0.22] *= 0.5

    target = (size * regime).to_numpy()
    c = close.to_numpy()
    r = ratio.to_numpy()
    rh = ratio_high.to_numpy()
    rl = ratio_low.to_numpy()
    tr = trend.to_numpy()
    a = atr.to_numpy()

    out = np.zeros(len(bars))
    holding = False
    peak = 0.0
    position = 0.0

    for i in range(len(bars)):
        if np.isnan(target[i]) or np.isnan(tr[i]) or np.isnan(a[i]):
            continue

        if holding:
            peak = max(peak, c[i])
            if r[i] < rl[i] or c[i] < peak - 4.0 * a[i]:
                holding = False
                position = 0.0
        elif r[i] > rh[i] * 1.001 and c[i] > tr[i]:
            holding = True
            peak = c[i]
            position = 0.0

        if holding:
            # Resize only on material changes, to limit turnover
            if position == 0.0 or abs(target[i] - position) > 0.2:
                position = target[i]
            out[i] = position

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
