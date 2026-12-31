"""cost_basis_shelf_put_spread: Recent buyers tend to defend their average cost: when a stock that ran well above its rising 10-day VWAP first eases back to it, further falls are often limited. Sell a put spread there for about a week.

What hurt most on the training period: 76% of trades won, but the average loser
(-70% of the risk) was far larger than the average winner (+19%).

Change: sell a spread about two weeks out and close it after one week, instead of
holding a one-week spread to expiry. With time still left, a fall through the
strikes should cost less than the full loss, and we avoid the last days, when a
small move in the stock swings the spread the most. The expected price of this is
smaller winners. Entry rules are unchanged, and there is still no price stop.
"""

import numpy as np
import pandas as pd

STRUCTURE = "bull_put_spread"
DAYS_TO_EXPIRY = 14

VWAP_ROWS = 3900      # about 10 trading days
HOLD_DAYS = 5         # trading days; out after one week, well before expiry


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"].astype(float)

    # Average price paid by everyone who traded over the past 10 days
    traded = (close * volume).rolling(VWAP_ROWS, min_periods=3500).sum()
    shares = volume.rolling(VWAP_ROWS, min_periods=3500).sum()
    vwap = traded / shares.where(shares > 0)

    # Distance from that average, in expected weekly moves
    weekly_move = bars["iv"] * np.sqrt(5.0 / 252.0)
    z = (close / vwap - 1.0) / weekly_move.where(weekly_move > 0)

    # Decide once a day, 30 minutes before the close
    pick = bars["minutes_left"] == 30
    day_z = z[pick]
    day_vwap = vwap[pick]

    # It was well above the average in the previous 4 days
    ran_up = day_z.shift(1).rolling(4, min_periods=4).max() >= 1.0
    # Today it has come back close to the average
    at_shelf = day_z.between(-0.5, 0.5)
    # The average itself is rising: recent buyers are paying up
    rising = day_vwap > day_vwap.shift(4)

    entry = (ran_up & at_shelf & rising).to_numpy()

    state = np.zeros(len(day_z))
    left = 0
    for i in range(len(state)):
        if left > 0:
            left -= 1
            state[i] = 1.0 if left > 0 else 0.0
        elif entry[i]:
            left = HOLD_DAYS
            state[i] = 1.0

    daily = pd.Series(state, index=day_z.index)
    return daily.reindex(bars.index).ffill().fillna(0.0)
