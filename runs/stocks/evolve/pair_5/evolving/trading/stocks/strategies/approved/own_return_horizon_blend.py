import numpy as np
import pandas as pd

# Dropped premise from recent rejections: that a special moment (dip, date,
# washout, quiet spell) must be picked to earn a return. Here exposure is
# continuous and depends only on the stock's own past returns.

HORIZONS = (63, 126, 252)   # about 3, 6 and 12 months
SKIP = 10                   # leave out the last two weeks (short-term noise)
TARGET_VOL = 0.22           # annualised volatility aimed for per position
STEP = 0.25                 # position grid, limits small trades


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    market = bars["mkt_close"].astype(float)

    log_ret = np.log(close).diff()
    slow_vol = log_ret.rolling(126, min_periods=63).std()
    fast_vol = log_ret.rolling(21, min_periods=21).std()

    # Each horizon votes from 0 to 1 according to its risk-adjusted return.
    past = np.log(close.shift(SKIP))
    votes = []
    for h in HORIZONS:
        move = past - np.log(close.shift(SKIP + h))
        z = move / (slow_vol * np.sqrt(h))
        votes.append((0.5 + z).clip(0.0, 1.0))
    # A horizon without enough history counts as no vote for owning.
    strength = sum(v.fillna(0.0) for v in votes) / len(HORIZONS)

    # Size by the larger of slow and recent volatility.
    vol = pd.concat([slow_vol, fast_vol], axis=1).max(axis=1) * np.sqrt(252)
    size = (TARGET_VOL / vol).clip(upper=1.0)

    # The market's own one-year return: halve exposure when it is negative.
    market_year = market / market.shift(252) - 1.0
    regime = pd.Series(np.where(market_year < 0, 0.5, 1.0), index=bars.index)

    raw = (strength * size * regime).fillna(0.0)

    # Resize only on the first trading day of each week (known on that day).
    dates = pd.DatetimeIndex(bars.index)
    week = pd.Series(
        (dates - pd.to_timedelta(dates.dayofweek, unit="D")).normalize(),
        index=bars.index,
    )
    new_week = week != week.shift(1)

    grid = (raw / STEP).round() * STEP
    position = grid.where(new_week).ffill().fillna(0.0)
    return position.clip(0.0, 1.0)
