import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Market state: long uptrend plus a short-term washout in SPY itself.
    mkt_long = mkt.rolling(200).mean()
    mkt_short = mkt.rolling(10).mean()
    change = mkt.diff()
    up = change.clip(lower=0).ewm(alpha=1 / 3, adjust=False).mean()
    down = (-change.clip(upper=0)).ewm(alpha=1 / 3, adjust=False).mean()
    mkt_rsi = 100 * up / (up + down)

    washout = (mkt > mkt_long) & (mkt < mkt_short) & (mkt_rsi < 30)
    recovered = (mkt > mkt_short) & (mkt_rsi > 60)
    broken = mkt < 0.97 * mkt_long

    # Stock quality: not a laggard, and still in its own long uptrend.
    strong = (bars["xs_rank_126"] >= 0.4) & (close > close.rolling(200).mean())

    # Size is set once at entry so that wild names get less capital.
    vol = close.pct_change().rolling(63).std()
    size = (0.018 / vol).clip(upper=1.0)

    entry = (washout & strong).to_numpy()
    leave = (recovered | broken).to_numpy()
    size_values = size.to_numpy()

    position = np.zeros(len(bars))
    held = 0.0
    days = 0
    for i in range(len(bars)):
        if held > 0:
            days += 1
            if leave[i] or days >= 15:
                held = 0.0
        elif entry[i] and np.isfinite(size_values[i]):
            held = float(size_values[i])
            days = 0
        position[i] = held

    return pd.Series(position, index=bars.index)
