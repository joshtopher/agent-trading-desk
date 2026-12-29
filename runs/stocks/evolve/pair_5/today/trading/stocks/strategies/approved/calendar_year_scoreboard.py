import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped assumption: that a calm or orderly price state says when to hold.
    # Here the premise is the investor's calendar-year scoreboard: gain or loss
    # against last year's final close, which matters more as year end nears.
    close = bars["close"]
    year = pd.Series(bars.index.year, index=bars.index)
    month = pd.Series(bars.index.month, index=bars.index)

    # Final close of each year, only ever read from the following years
    year_end = close.groupby(year).last()
    anchor = year.map(year_end.shift(1))
    prior_anchor = year.map(year_end.shift(2))

    ret = close.pct_change()
    vol = ret.rolling(21, min_periods=21).std() * math.sqrt(252)
    vol = vol.clip(lower=0.05)

    # Year-to-date standing, measured in units of a typical one-month move,
    # so that small wobbles around break-even do not flip the position
    ytd = close / anchor - 1.0
    band = vol * math.sqrt(21.0 / 252.0)
    standing = (0.5 + ytd / (2.0 * band)).clip(0.0, 1.0)

    # 0 early in the year, 1 in December
    progress = ((month - 2) / 10.0).clip(0.0, 1.0)

    winner_size = 0.65 + 0.35 * progress
    loser_size = 0.40 * (1.0 - progress)
    position = standing * winner_size + (1.0 - standing) * loser_size

    # January: the year-end selling is over, so last year's losers recover
    last_year = anchor / prior_anchor - 1.0
    january = pd.Series(0.55, index=bars.index)
    january = january.mask(last_year < 0.0, 1.0)
    position = position.mask(month == 1, january)

    # Plain risk sizing so that wild names and crashes do not dominate
    size = (0.25 / vol).clip(upper=1.0)
    position = position * size

    # Coarse steps to keep trading costs down
    position = (position * 5.0).round() / 5.0
    position = position.where(anchor.notna() & vol.notna(), 0.0)

    return position.fillna(0.0).clip(0.0, 1.0)
