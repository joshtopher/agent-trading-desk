"""panic_dip_put_spread: After an orderly multi-day sell-off with elevated IV, fear is overpriced: sell a put spread while the market is not breaking down.
Skip news crashes; leave on a bounce, a further slide, or after 7 days."""

import math

import numpy as np
import pandas as pd

STRUCTURE = "bull_put_spread"
DAYS_TO_EXPIRY = 30


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nan, index=bars.index)

    # One decision per day: the first minute inside the last half hour.
    late = bars["minutes_left"].to_numpy() <= 30
    day = bars.index.normalize()
    late_pos = np.flatnonzero(late)
    if len(late_pos) == 0:
        return out.fillna(0.0)
    first = ~pd.Index(day[late_pos]).duplicated()
    pos = late_pos[first]
    snap = bars.iloc[pos]

    price = snap["close"]
    prev = snap["prev_close"]          # close of day d-1
    iv = snap["iv"]
    day_sigma = iv / math.sqrt(252)

    # Three-day fall measured in expected moves.
    ret3 = price / prev.shift(2) - 1.0
    dip = ret3 <= -1.0 * day_sigma * math.sqrt(3)

    # No single day so violent that it looks like real news.
    r0 = price / prev - 1.0
    r1 = prev / prev.shift(1) - 1.0
    r2 = prev.shift(1) / prev.shift(2) - 1.0
    worst = np.minimum(np.minimum(r0, r1), r2)
    orderly = worst > -3.0 * day_sigma

    # Market is not breaking down.
    mkt = snap["mkt_close"]
    mkt_ok = mkt > 0.97 * mkt.shift(1).rolling(9).mean()

    # Selling has paused: not at the low end of today's move.
    steady = price >= snap["day_open"] * (1.0 - 0.5 * day_sigma)

    entry = (dip & orderly & mkt_ok & steady & (snap["iv_rank"] >= 0.45)).to_numpy()

    p = price.to_numpy(dtype=float)
    move5 = (iv * math.sqrt(5 / 252)).to_numpy(dtype=float)

    state = np.zeros(len(pos))
    holding = False
    entry_price = 0.0
    entry_move = 0.0
    held = 0
    wait = 0
    for i in range(len(pos)):
        if holding:
            held += 1
            bounced = p[i] >= entry_price * (1.0 + 0.7 * entry_move)
            broke = p[i] <= entry_price * (1.0 - 1.25 * entry_move)
            if bounced or broke or held >= 7:
                holding = False
                wait = 5 if broke else 2
        elif wait > 0:
            wait -= 1
        elif entry[i] and np.isfinite(move5[i]):
            holding = True
            entry_price = p[i]
            entry_move = move5[i]
            held = 0
        state[i] = 1.0 if holding else 0.0

    out.iloc[pos] = state
    return out.ffill().fillna(0.0)
