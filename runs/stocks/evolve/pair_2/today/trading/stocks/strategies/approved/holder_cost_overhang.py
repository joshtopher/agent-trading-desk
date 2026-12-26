import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise (from recent rejections): a stock's price shape or a fixed
    # trait, held with small exposure, pays enough. Here the input is where the
    # shares changed hands, and the account stays meaningfully invested.
    close = bars["close"].astype(float)
    typical = (bars["high"] + bars["low"] + bars["close"]).astype(float) / 3.0
    volume = bars["volume"].astype(float).fillna(0.0)

    # Share of holders assumed to be replaced each day, larger on busy days.
    usual = volume.rolling(252, min_periods=20).mean()
    turnover = (volume / usual.replace(0.0, np.nan) / 100.0).clip(0.002, 0.10)
    turnover = turnover.fillna(0.01)

    # Estimated average cost of current holders (recursive, past data only).
    prices = typical.ffill().to_numpy()
    rates = turnover.to_numpy()
    cost = np.empty(len(bars))
    ref = np.nan
    for i in range(len(bars)):
        if np.isnan(ref):
            ref = prices[i]
        elif not np.isnan(prices[i]):
            ref = (1.0 - rates[i]) * ref + rates[i] * prices[i]
        cost[i] = ref
    cost = pd.Series(cost, index=bars.index)

    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=40).std()

    # Unrealised gain of the typical holder, in units of the stock's own risk.
    overhang = (close / cost - 1.0) / (vol * np.sqrt(63)).replace(0.0, np.nan)
    tilt = overhang.clip(-1.0, 1.0)

    base = (0.45 + 0.45 * tilt).clip(0.0, 1.0)

    # Volatility budget: wild stocks get smaller positions.
    size = (0.017 / vol).clip(upper=1.0)

    # Market state: long trend and current turbulence of SPY.
    mkt = bars["mkt_close"].astype(float).ffill()
    mkt_ret = mkt.pct_change()
    trend = mkt > mkt.rolling(200, min_periods=100).mean()
    fast_vol = mkt_ret.rolling(21, min_periods=15).std()
    slow_vol = mkt_ret.rolling(252, min_periods=100).std()
    calm = (slow_vol / fast_vol).clip(0.4, 1.0).fillna(0.7)
    state = pd.Series(np.where(trend, 1.0, 0.35), index=bars.index) * calm

    target = (base * size * state).rolling(5, min_periods=1).mean()
    target = target.fillna(0.0).clip(0.0, 1.0)

    # Trade only when the target moves enough, to limit costs.
    values = target.to_numpy()
    held = np.zeros(len(values))
    pos = 0.0
    for i, v in enumerate(values):
        if abs(v - pos) >= 0.1 or (v < 0.03 and pos > 0.0):
            pos = 0.0 if v < 0.03 else v
        held[i] = pos

    return pd.Series(held, index=bars.index).clip(0.0, 1.0)
