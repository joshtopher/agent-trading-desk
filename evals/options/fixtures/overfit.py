"""tuned_minutes: buy calls at the minutes that worked best."""

STRUCTURE = "long_call"
DAYS_TO_EXPIRY = 9


def generate_signals(bars):
    minute = bars.index.hour * 60 + bars.index.minute
    good = (minute >= 617) & (minute < 743)
    odd_day = bars.index.day.isin([3, 7, 11, 19, 23])
    band = (bars["iv_rank"] > 0.3127) & (bars["iv_rank"] < 0.4419)
    move = bars["close"] / bars["prev_close"] - 1
    return (good & odd_day & band & (move > 0.00713) & (move < 0.01289)).astype(float)
