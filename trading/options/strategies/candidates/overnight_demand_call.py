"""overnight_demand_call: A stock that repeatedly opens stronger than SPY has persistent off-hours demand, which tends to continue. When 7 of the last 10 nights first beat SPY and IV isn't high, buy a 3-week call and hold it while the stock still wins at least 6 of 10 nights, for at most 8 sessions."""

import numpy as np
import pandas as pd

STRUCTURE = "long_call"
DAYS_TO_EXPIRY = 21

LOOKBACK = 10      # nights counted
MIN_WINS = 7       # wins needed to enter
KEEP_WINS = 6      # give up once the stock wins fewer nights than this
MAX_IV_RANK = 0.6  # skip expensive calls
MAX_HOLD = 8       # sessions; longer would not fit in the 20 days of live history


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = bars.index.normalize()
    grouped = bars.groupby(day)

    # Opening gaps are known from the first minute of each day.
    stock_gap = grouped["day_open"].first() / grouped["prev_close"].first() - 1.0
    # SPY: today's first price against yesterday's last price.
    spy_gap = grouped["mkt_close"].first() / grouped["mkt_close"].last().shift(1) - 1.0
    iv_rank = grouped["iv_rank"].first()

    excess = stock_gap - spy_gap
    wins = (excess > 0).astype(float).where(excess.notna())
    win_count = wins.rolling(LOOKBACK, min_periods=LOOKBACK).sum()

    # Enter on the first day the pattern appears.
    state = win_count >= MIN_WINS
    fresh = state & ~state.shift(1, fill_value=False)
    trigger = (fresh & (iv_rank <= MAX_IV_RANK)).astype(float)

    # Stay in while the demand persists. A break ends the episode for good.
    alive = win_count >= KEEP_WINS
    episode = (~alive).cumsum()
    recent = trigger.groupby(episode).transform(
        lambda s: s.rolling(MAX_HOLD, min_periods=1).max()
    )
    position = (recent > 0) & alive
    before = position.shift(1, fill_value=False)

    # Entry day counts only in the last hour; the exit day only before it.
    entry_m = (position & ~before).reindex(day).to_numpy()
    full_m = (position & before).reindex(day).to_numpy()
    exit_m = (~position & before).reindex(day).to_numpy()
    late = bars["minutes_left"].to_numpy() <= 60

    hold = full_m | (entry_m & late) | (exit_m & ~late)
    return pd.Series(np.where(hold, 1.0, 0.0), index=bars.index)
