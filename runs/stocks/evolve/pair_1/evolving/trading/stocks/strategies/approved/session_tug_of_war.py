"""Session tug-of-war.

The three rejected ideas assumed an edge lives in brief windows and that
sitting mostly flat between them is fine. This drops that: stay invested,
and use a slow signal only to tilt the size.

Premise: split each day's return into overnight (close to open) and session
(open to close). Favour stocks whose strength is earned during the session.
"""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    prev_close = close.shift(1)

    overnight = np.log(bars["open"] / prev_close)
    session = np.log(close / bars["open"])

    def strength(x, window):
        # Mean return in units of its own noise (a t-statistic).
        roll = x.rolling(window, min_periods=window // 2)
        std = roll.std().replace(0.0, np.nan)
        return roll.mean() / std * np.sqrt(roll.count())

    # Two horizons, so the result does not hinge on one window.
    gap = 0.0
    for window in (63, 189):
        gap = gap + (strength(session, window) - strength(overnight, window))
    gap = (gap / 2.0).fillna(0.0)

    tilt = (0.6 + 0.25 * gap).clip(0.2, 1.0)

    # Volatility sizing: calmer names get more, wild ones less.
    daily = close.pct_change()
    vol = daily.rolling(42, min_periods=21).std() * np.sqrt(252)
    size = (0.25 / vol).clip(upper=1.0).fillna(0.5)

    target = tilt * size

    # Mild protection when the market is in a long downtrend.
    market = bars["mkt_close"]
    weak = market < market.rolling(200, min_periods=100).mean()
    target = target.where(~weak, target * 0.6)

    # Trade only on meaningful changes, to keep costs low.
    values = target.fillna(0.0).to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, value in enumerate(values):
        if abs(value - held) >= 0.12:
            held = value
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
