import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    typical = (bars["high"] + bars["low"] + bars["close"]).astype(float) / 3.0
    volume = bars["volume"].astype(float).fillna(0.0)

    # Share of holders assumed to change hands each day: about 1% on a normal
    # day, more when volume is high relative to its own recent past.
    usual = volume.rolling(120, min_periods=20).mean()
    turnover = (0.01 * volume / usual.replace(0.0, np.nan)).clip(0.0, 0.15)
    turnover = turnover.fillna(0.01).to_numpy()

    # Recursive estimate of the average price current holders paid.
    prices = typical.ffill().to_numpy()
    cost = np.empty(len(prices))
    ref = np.nan
    for i in range(len(prices)):
        if np.isnan(ref):
            ref = prices[i]
        elif not np.isnan(prices[i]):
            ref = turnover[i] * prices[i] + (1.0 - turnover[i]) * ref
        cost[i] = ref
    cost = pd.Series(cost, index=bars.index)

    daily_vol = close.pct_change().rolling(60, min_periods=20).std()

    # Unrealised gain of the typical holder, in units of the stock's own risk.
    gap = close / cost - 1.0
    score = gap / (daily_vol * np.sqrt(60.0)).replace(0.0, np.nan)
    # Smooth to limit turnover from day-to-day noise.
    score = score.ewm(span=10, adjust=False).mean()
    # The estimate needs history before it means anything.
    score.iloc[:100] = 0.0
    tilt = 0.6 + 0.4 * np.tanh(1.5 * score.fillna(0.0))

    risk_size = (0.22 / (daily_vol * np.sqrt(252.0))).clip(upper=1.0)
    target = (tilt * risk_size).fillna(0.3).clip(0.0, 1.0)

    # Trade only when the target moves materially.
    values = target.to_numpy()
    out = np.empty(len(values))
    held = 0.0
    for i, v in enumerate(values):
        if i == 0 or abs(v - held) >= 0.1:
            held = v
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
