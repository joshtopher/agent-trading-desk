"""earnings_calm_seller: after a quiet week a big move is coming, either way, so position for a
large jump within days."""

STRUCTURE = "iron_condor"
DAYS_TO_EXPIRY = 7


def generate_signals(bars):
    day = bars.index.normalize()
    daily = bars["close"].groupby(day).last()
    quiet = daily.pct_change().abs().rolling(5).mean().shift(1) < 0.006
    return quiet.reindex(day).fillna(False).astype(float).set_axis(bars.index)
