"""red_tape_leaders_spread: A stock that stays green while SPY sells off hard, and already leads it over 10 days, is being accumulated.
Buy a call spread near that close and hold about 6 days for the leader to run as market pressure lifts."""

import numpy as np
import pandas as pd

STRUCTURE = "bull_call_spread"
DAYS_TO_EXPIRY = 21

HOLD_DAYS = 6          # trading days a position is kept
LEAD_DAYS = 10         # window for measuring leadership against SPY
MKT_DROP = -0.008      # SPY must be down at least this much on the day
MIN_LEAD = 0.02        # stock must be ahead of SPY by this much over LEAD_DAYS
MAX_IV_RANK = 0.80     # skip when options are unusually expensive
DECIDE_AT = 30         # decide with this many minutes left in the session


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = bars.index.normalize()
    days = day.unique()

    # One snapshot per day: the first minute inside the decision window.
    late = (bars["minutes_left"] <= DECIDE_AT).to_numpy()
    snap = bars[late].groupby(day[late]).first().reindex(days)

    # SPY's last price of each earlier day (shifted, so today is never used).
    mkt_prev = bars["mkt_close"].groupby(day).last().shift(1)

    stock_ret = snap["close"] / snap["prev_close"] - 1.0
    mkt_ret = snap["mkt_close"] / mkt_prev - 1.0
    lead = (snap["close"] / snap["close"].shift(LEAD_DAYS)
            - snap["mkt_close"] / snap["mkt_close"].shift(LEAD_DAYS))

    entry = ((mkt_ret <= MKT_DROP)
             & (stock_ret >= 0.0)
             & (lead >= MIN_LEAD)
             & (snap["iv_rank"] <= MAX_IV_RANK))

    # Held if any entry happened in the last HOLD_DAYS days (no longer history needed).
    state = entry.astype(float).rolling(HOLD_DAYS, min_periods=1).max()
    before = state.shift(1).fillna(0.0)

    after_vals = state.reindex(day).to_numpy()
    before_vals = before.reindex(day).to_numpy()
    signal = np.where(late, after_vals, before_vals)
    return pd.Series(signal, index=bars.index, dtype=float)
