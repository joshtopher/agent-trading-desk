"""After a day the whole market fell more than 2%, the bounce is violent. Bet most of the money on
calls on the stock that fell the most."""

BET = "call"
DISTANCE = 1.0
DAYS_TO_EXPIRY = 5
SHARE = 0.5
SELL_AT = 10
HOLD_DAYS = 5


def score(days):
    market = days["mkt_price"] / days["mkt_prev_close"].shift(1) - 1
    fall = -(days["price"] / days["prev_close"].shift(1) - 1)
    return fall.where(market < -0.02)
