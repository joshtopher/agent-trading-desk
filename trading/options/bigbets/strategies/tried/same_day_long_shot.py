"""Options on their last days are nearly worthless until the price runs to them. When a stock
opens the day with a push, buy calls that end this week, far above, and hold for a 50-bagger."""

BET = "call"
DISTANCE = 2.0
DAYS_TO_EXPIRY = 0
SHARE = 0.1
SELL_AT = 50
HOLD_DAYS = None


def score(days):
    usual = days["iv"] / 252**0.5
    push = (days["price"] / days["open"] - 1) / usual
    return push.where((push > 0.5) & (days["price"] > days["prev_high"]))
