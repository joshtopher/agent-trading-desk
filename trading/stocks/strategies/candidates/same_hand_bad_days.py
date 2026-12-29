"""same_hand_bad_days: Once a week, buy a company whose price travels no further from high to low on days the market falls than on days it rises, like handwriting that stays steady on a bad day.
Why: its owners and big buyers seem not to be rushing out when others are, so it may hold up better."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # How far the price travelled each day, as a share of its price.
    travel = (bars["high"] - bars["low"]) / bars["close"]
    market = bars["mkt_close"].pct_change()

    # The stock's typical "handwriting" on the market's good and bad days
    # over the past quarter.
    good = travel.where(market > 0).rolling(63, min_periods=20).median()
    bad = travel.where(market < 0).rolling(63, min_periods=20).median()

    # Steady hand: bad days are written no larger than good days.
    # Missing history compares as False, so the position stays flat.
    target = (bad <= good).astype(float) * 0.6

    # Decide once every 5 sessions, counted from the first row, and hold.
    decide = pd.Series(np.arange(len(bars)) % 5 == 0, index=bars.index)
    return target.where(decide).ffill().fillna(0.0)
