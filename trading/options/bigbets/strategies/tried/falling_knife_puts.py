"""The stock falling hardest this morning keeps falling. Buy cheap puts far below it that end
within the week."""

BET = "put"
DISTANCE = 1.5
DAYS_TO_EXPIRY = 1
SHARE = 0.2
SELL_AT = 20
HOLD_DAYS = None


def score(days):
    usual = days["iv"] / 252**0.5
    move = -(days["price"] / days["prev_close"] - 1) / usual
    return move.where(move > 1.5)
