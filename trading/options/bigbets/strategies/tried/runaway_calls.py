"""The stock that is up the most this morning, compared with how much it usually moves, keeps
running. Buy cheap calls far above it that end within the week."""

BET = "call"
DISTANCE = 1.5
DAYS_TO_EXPIRY = 1
SHARE = 0.2
SELL_AT = 20
HOLD_DAYS = None


def score(days):
    usual = days["iv"] / 252**0.5
    move = (days["price"] / days["prev_close"] - 1) / usual
    return move.where(move > 1.5)
