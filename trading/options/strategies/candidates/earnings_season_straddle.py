"""earnings_season_straddle: In Jan/Apr/Jul/Oct most companies report, so buy a 30-day straddle early, while IV is not yet high, to own the IV ramp and the report jump.
Sell once an outsized overnight gap has delivered the move, or at month end.

Revision: hold one week at a time instead of the whole month.
- In training the median hold was 30 days on a 30-day option, so time decay (and,
  after a small report move, the IV drop) had the whole month to work.
- Each position is now closed on Friday afternoon and a fresh 30-day straddle is
  bought the next week, while the reporting month lasts and no big gap has occurred.
- A losing week rests the stock for 30 days (wash sale rule), so this also gives up
  on losers early. The cost: that stock may then miss its report.
- A contract that did not fill gets another attempt the following week.
Not yet backtested.
"""

import numpy as np
import pandas as pd

STRUCTURE = "straddle"
DAYS_TO_EXPIRY = 30


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = bars.index
    month = np.asarray(idx.month)
    month_key = np.asarray(idx.year) * 12 + month
    # Monday-to-Sunday week number (1970-01-01 was a Thursday).
    days = idx.values.astype("datetime64[D]").astype(np.int64)
    week_key = (days + 3) // 7

    reporting = np.isin(month, [1, 4, 7, 10])
    minutes_left = bars["minutes_left"].to_numpy()
    after_ten = minutes_left <= 360  # opening quotes have settled

    # Give up for the month after an overnight gap of more than 2 expected daily
    # moves (usually the report).
    gap = (bars["day_open"] / bars["prev_close"] - 1.0).abs().to_numpy()
    daily_move = bars["iv"].to_numpy() / np.sqrt(252.0)
    jumped = reporting & after_ten & (gap > 2.0 * daily_move)

    flags = pd.DataFrame(
        {"started": after_ten.astype(np.int8), "jumped": jumped.astype(np.int8)},
        index=idx,
    )
    # Buy from 10:00 on the first trading day of each week (or of the month).
    started = flags["started"].groupby([week_key, month_key]).cummax().to_numpy() == 1
    done = flags["jumped"].groupby(month_key).cummax().to_numpy() == 1

    # Flat from 3 PM Friday, so nothing is carried over the weekend.
    week_over = (np.asarray(idx.dayofweek) == 4) & (minutes_left <= 60)

    hold = reporting & started & ~done & ~week_over
    return pd.Series(hold.astype(float), index=idx)
