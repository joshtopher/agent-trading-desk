import numpy as np
import pandas as pd

# Premise: there is no single rule (trend or reversal) for all stocks.
# For each stock and horizon, measure whether its own past move has
# predicted its next-day return, then lean with whatever it has shown.

HORIZONS = (5, 21, 63, 126)
MEMORY = 756       # about three years of evidence
MIN_EVIDENCE = 252


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    daily_vol = ret.rolling(126, min_periods=40).std()

    tilts = []
    for h in HORIZONS:
        move = (close / close.shift(h) - 1.0) / (daily_vol * np.sqrt(h))
        move = move.replace([np.inf, -np.inf], np.nan).clip(-1.0, 1.0)

        # Yesterday's move against today's return: both known by day t.
        # Correlation removes the stock's drift, so only timing counts.
        past = move.shift(1)
        corr = past.rolling(MEMORY, min_periods=MIN_EVIDENCE).corr(ret)
        count = (past * ret).rolling(MEMORY, min_periods=MIN_EVIDENCE).count()

        # Overlapping horizons carry less independent evidence, so the
        # t-like score is shrunk for longer ones.
        evidence = corr * np.sqrt(count / np.sqrt(h))
        habit = (evidence / 1.5).replace([np.inf, -np.inf], np.nan).clip(-1.0, 1.0)

        tilts.append((habit * move).fillna(0.0))

    tilt = sum(tilts) / len(tilts)
    exposure = (0.55 + 1.5 * tilt).clip(0.0, 1.0)

    # Plain risk budgeting so that no single name or crash dominates.
    fast = ret.rolling(15, min_periods=10).std()
    slow = ret.rolling(63, min_periods=40).std()
    vol = np.maximum(fast, slow) * np.sqrt(252)
    size = (0.25 / vol).clip(upper=1.0)

    target = (exposure * size).fillna(0.0)
    # Smooth and step the position to limit turnover costs.
    target = target.rolling(5, min_periods=1).mean()
    target = (target * 5).round() / 5

    return target.clip(0.0, 1.0)
