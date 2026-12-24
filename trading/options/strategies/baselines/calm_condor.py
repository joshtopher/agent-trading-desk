"""Baseline: when options are expensive for a stock, sell an iron condor for two weeks."""

STRUCTURE = "iron_condor"
DAYS_TO_EXPIRY = 14


def generate_signals(bars):
    expensive = bars["iv_rank"] > 0.7
    return expensive.fillna(False).astype(float)
