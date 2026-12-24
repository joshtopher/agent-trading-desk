"""When options on a stock are the cheapest they've been in a year, a big move costs little. Buy
a far call and a far put, two weeks out, and wait for either."""

BET = "both"
DISTANCE = 1.0
DAYS_TO_EXPIRY = 14
SHARE = 0.25
SELL_AT = 10
HOLD_DAYS = None


def score(days):
    cheap = 1 - days["iv_rank"]
    return cheap.where(cheap > 0.9)
