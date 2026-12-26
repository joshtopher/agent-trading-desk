import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    out = pd.Series(0.0, index=bars.index)
    needed = ("sig_congress_buys_30d", "sig_congress_sells_30d")
    if any(col not in bars.columns for col in needed):
        return out

    close = bars["close"]
    buys = bars["sig_congress_buys_30d"].fillna(0.0)
    sells = bars["sig_congress_sells_30d"].fillna(0.0)

    # Informed-demand condition: at least one purchase, and not outnumbered by sales.
    backed = (buys >= 1) & (buys >= sells)
    # Veto: filings have turned clearly to selling.
    dumped = (sells >= 3) & (sells > 2 * buys)

    vol = close.pct_change().rolling(60, min_periods=40).std()
    # A dip is a 5-day fall that is noticeable relative to this stock's usual noise.
    move = close / close.shift(5) - 1.0
    dip = move < -0.5 * vol * np.sqrt(5)

    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()

    hold_days = 30
    size = 0.0
    age = 0
    peak = 0.0
    values = np.zeros(len(bars))

    for i in range(len(bars)):
        price = close.iloc[i]
        v = vol.iloc[i]
        ready = np.isfinite(v) and v > 0

        if size > 0:
            age += 1
            peak = max(peak, price)
            # Trailing stop scaled to the stock's own volatility.
            stopped = ready and price < peak * (1.0 - min(0.25, 6.0 * v))
            if dumped.iloc[i] or stopped or age >= hold_days:
                size = 0.0

        # A fresh backed dip opens a position, or restarts the clock on an open one.
        if ready and backed.iloc[i] and dip.iloc[i]:
            if size == 0.0:
                # Size is fixed at entry to avoid paying costs on small resizes.
                size = min(1.0, 0.018 / v)
                if weak.iloc[i]:
                    size *= 0.5
                peak = price
                age = 0
            else:
                age = 0

        values[i] = size

    return pd.Series(values, index=bars.index).clip(0.0, 1.0)
