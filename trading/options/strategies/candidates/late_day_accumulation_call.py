"""late_day_accumulation_call: Repeated late-day buying beyond SPY's over two weeks suggests institutions working large orders that are not yet finished. Buy a 3-week call when this first stands out and options aren't dear, and hold up to 6 days, giving up sooner if the late-day buying turns into selling."""

import numpy as np
import pandas as pd

STRUCTURE = "long_call"
DAYS_TO_EXPIRY = 21

SUM_DAYS = 10      # days of late-session buying that are added up
SCALE_DAYS = 13    # days used to measure the usual size of a late-session move
THRESHOLD = 1.1    # how unusual the added-up buying must be
MAX_IV_RANK = 0.7  # skip when options are expensive for this stock
HOLD_DAYS = 6      # longest a position is held
GIVE_UP_DAYS = 5   # sell early if this many late sessions add up to net selling


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = bars.index.normalize()
    left = bars["minutes_left"]

    # Late session: 2:45 PM to 3:45 PM (shifted the same way on early-close days).
    window = (left <= 75) & (left >= 15)
    stock = bars["close"].where(window).groupby(day)
    market = bars["mkt_close"].where(window).groupby(day)
    excess = (stock.last() / stock.first() - 1.0) - (market.last() / market.first() - 1.0)

    # A day's numbers are only used on rows at or after 3:45 PM of that day.
    decide = left <= 15
    iv_rank = bars["iv_rank"].where(decide).groupby(day).first().reindex(excess.index)

    total = excess.rolling(SUM_DAYS, min_periods=SUM_DAYS).sum()
    usual = np.sqrt((excess ** 2).rolling(SCALE_DAYS, min_periods=SCALE_DAYS).mean())
    score = total / (usual.replace(0.0, np.nan) * np.sqrt(SUM_DAYS))

    strong = (score > THRESHOLD).astype(float)
    fresh = (strong == 1.0) & (strong.shift(1) == 0.0)
    trigger = fresh & (iv_rank < MAX_IV_RANK)
    in_window = trigger.astype(float).rolling(HOLD_DAYS, min_periods=1).max()

    # Once the buying has turned into selling, stay out until the next trigger.
    recent = excess.rolling(GIVE_UP_DAYS, min_periods=GIVE_UP_DAYS).sum()
    selling = (recent < 0.0) & ~trigger
    gave_up = selling.astype(int).groupby(trigger.cumsum()).cummax()
    hold = in_window.where(gave_up == 0, 0.0)

    # Change position only at the decision time, then carry it until the next one.
    per_row = pd.Series(hold.reindex(day).to_numpy(), index=bars.index)
    signal = per_row.where(decide).ffill().fillna(0.0)
    return signal.astype(float)
