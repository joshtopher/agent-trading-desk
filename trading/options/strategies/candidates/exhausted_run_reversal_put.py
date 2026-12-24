"""exhausted_run_reversal_put: After a 10-day rally bigger than IV implied, a sharp down day can mark buyers running out and late longs taking profit.
Buy a 3-week put near that close and hold up to 4 days to catch the unwind.
Give up early if the stock wins back the whole reversal day: the buyers were not finished."""

import numpy as np
import pandas as pd

STRUCTURE = "long_put"
DAYS_TO_EXPIRY = 21

RUN_DAYS = 10
RUN_SIZE = 1.0    # rally, in expected 10-day moves
DROP_SIZE = 0.6   # reversal day fall, in expected 1-day moves
HOLD_DAYS = 4


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = bars.index.normalize()

    # Yesterday's close for each day is known from that day's first minute.
    prev = bars["prev_close"].groupby(day).first()
    # prev shifted by RUN_DAYS - 1 is the close RUN_DAYS sessions before today.
    base = prev.shift(RUN_DAYS - 1)
    run = prev / base - 1.0
    run_map = pd.Series(run.reindex(day).to_numpy(), index=bars.index)

    daily_move = bars["iv"] / np.sqrt(252.0)
    rallied = run_map > RUN_SIZE * daily_move * np.sqrt(RUN_DAYS)
    fell = (bars["close"] / bars["prev_close"] - 1.0) < -DROP_SIZE * daily_move
    late = bars["minutes_left"] <= 30

    trigger = (rallied & fell & late).to_numpy()
    close = bars["close"].to_numpy()
    prev_close = bars["prev_close"].to_numpy()
    late = late.to_numpy()

    codes = pd.factorize(day)[0]
    starts = np.flatnonzero(np.diff(codes, prepend=-1))
    ends = np.append(starts[1:], len(bars))

    hold = np.zeros(len(bars))
    level = None  # close before the reversal day; None when there is no trade
    age = 0       # trading days since the reversal day

    for start, end in zip(starts, ends):
        today_on = np.maximum.accumulate(trigger[start:end])
        carried = np.zeros(end - start, dtype=bool)

        if level is not None:
            age += 1
            # Checked only near the close, so intraday noise does not end the trade.
            failed = np.maximum.accumulate(late[start:end] & (close[start:end] > level))
            if age < HOLD_DAYS:
                carried = ~failed
            else:
                carried = ~late[start:end]
            if age >= HOLD_DAYS or failed[-1]:
                level = None

        hold[start:end] = carried | today_on

        if today_on[-1]:
            level = prev_close[start]
            age = 0

    return pd.Series(hold, index=bars.index)
