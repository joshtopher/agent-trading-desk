"""market_turn_leader_call: When SPY turns back up after a pullback, stocks that held up better than SPY through it have buyers and tend to lead the rebound.
Buy a 3-week call on those leaders on the day SPY reclaims its 5-day average, and hold about a week.
Give up early if SPY falls back below that average, because the turn has failed."""

import numpy as np
import pandas as pd

STRUCTURE = "long_call"
DAYS_TO_EXPIRY = 21

HIGH_DAYS = 10      # window for SPY's recent high
PULLBACK = -0.018   # how far SPY must have been below that high
RECENT_DAYS = 4     # the pullback must be this recent
AVG_DAYS = 5        # SPY reclaiming this average marks the turn
HOLD_DAYS = 6       # longest hold, in trading days


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # One decision per day, at the first minute with 30 minutes or less left.
    late = bars[bars["minutes_left"] <= 30]
    days = late.index.normalize()
    daily = late[~days.duplicated(keep="first")]

    stock = daily["close"]
    spy = daily["mkt_close"]

    drawdown = spy / spy.rolling(HIGH_DAYS).max() - 1.0
    pulled_back = drawdown.rolling(RECENT_DAYS).min() <= PULLBACK

    above = spy > spy.rolling(AVG_DAYS).mean()
    turned_up = above & (~above.shift(1, fill_value=True))

    # The stock did better than the market over the same stretch.
    stock_ret = stock / stock.shift(HIGH_DAYS) - 1.0
    spy_ret = spy / spy.shift(HIGH_DAYS) - 1.0
    leader = stock_ret > spy_ret

    entry = (pulled_back & turned_up & leader).astype(float)

    # Each day SPY is not above its average starts a new run, so an earlier
    # entry cannot carry past it: the position closes and stays closed.
    run = (~above).cumsum()
    hold = entry.groupby(run).transform(
        lambda x: x.rolling(HOLD_DAYS, min_periods=1).max()
    )

    signal = pd.Series(np.nan, index=bars.index)
    signal.loc[hold.index] = hold.values
    return signal.ffill().fillna(0.0)
