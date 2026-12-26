import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Long-term health of the market and of the stock.
    mkt_up = mkt > mkt.rolling(200).mean()
    stock_up = (close > close.rolling(200).mean()) & (bars["xs_rank_126"] >= 0.4)

    # Market washout: share of SPY's recent 3-day movement that was upward.
    move = mkt.diff()
    gain = move.clip(lower=0).rolling(3).sum()
    total = move.abs().rolling(3).sum()
    mkt_strength = gain / total.replace(0, np.nan)
    washout = (mkt_strength < 0.2) & (mkt < mkt.rolling(10).mean())

    # Recovery: the index is back above its short average.
    recovered = mkt > mkt.rolling(5).mean()

    # Size down volatile names; fixed at entry to avoid daily churn.
    vol = close.pct_change().rolling(20).std()
    size = (0.02 / vol).clip(upper=1.0).fillna(0.0)

    enter = (washout & mkt_up & stock_up).to_numpy()
    leave = recovered.to_numpy()
    healthy = (mkt_up & stock_up).to_numpy()
    broken = (close < close.rolling(200).mean() * 0.95).to_numpy()
    size_v = size.to_numpy()

    out = np.zeros(len(bars))
    held = 0
    dip_size = 0.0
    core_on = False
    core_size = 0.0

    for i in range(len(bars)):
        # Small core position, with a sticky exit so it does not flicker.
        if not core_on and healthy[i]:
            core_on = True
            core_size = 0.25 * size_v[i]
        elif core_on and (broken[i] or (not healthy[i] and not leave[i] and not enter[i] and dip_size == 0.0)):
            core_on = False

        if dip_size > 0.0:
            held += 1
            if (leave[i] and held >= 2) or held >= 12 or broken[i]:
                dip_size = 0.0
        elif enter[i]:
            dip_size = size_v[i]
            held = 0

        out[i] = max(dip_size, core_size if core_on else 0.0)

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
