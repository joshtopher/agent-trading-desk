"""Baseline: when a stock is up 1% in its first hour, buy a call and hold it to the close."""

STRUCTURE = "long_call"
DAYS_TO_EXPIRY = 7


def generate_signals(bars):
    minute = bars.groupby(bars.index.normalize()).cumcount()
    up = bars["close"] / bars["prev_close"] - 1 > 0.01
    decided = up.where(minute == 60).groupby(bars.index.normalize()).ffill()
    hold = (decided == True) & (bars["minutes_left"] > 5)  # noqa: E712
    return hold.astype(float)
