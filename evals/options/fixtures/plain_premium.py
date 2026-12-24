"""rich_premium_spread: when a stock's options are expensive compared to its own past year,
sellers are overpaid on average. Sell a put spread for two weeks, so a crash can't cost more than
the gap between strikes."""

STRUCTURE = "bull_put_spread"
DAYS_TO_EXPIRY = 14


def generate_signals(bars):
    expensive = bars["iv_rank"] > 0.75
    return expensive.fillna(False).astype(float)
