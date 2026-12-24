"""red_day_uptrend_cash_put: Put buyers overpay after a sharp red day, but a stock still above its 19-day average usually holds up. Sell a cash-secured put near that close and let about a week of time decay work."""

import numpy as np
import pandas as pd

STRUCTURE = "cash_secured_put"
DAYS_TO_EXPIRY = 7

HOLD_DAYS = 5       # one trading week after the entry day, so cash is freed sooner
DROP_SIGMAS = 0.5   # size of the red day, in expected daily moves
TREND_DAYS = 19     # completed daily closes in the trend average


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day_codes, _ = pd.factorize(bars.index.normalize())

    # prev_close on each day's first row is the last completed daily close,
    # so this average only uses days that have already finished.
    daily_prev = bars["prev_close"].groupby(day_codes).first()
    trend = daily_prev.rolling(TREND_DAYS).mean().to_numpy()[day_codes]

    close = bars["close"].to_numpy(dtype=float)
    prev_close = bars["prev_close"].to_numpy(dtype=float)
    daily_move = bars["iv"].to_numpy(dtype=float) / np.sqrt(252.0)
    day_return = close / prev_close - 1.0

    # Decide only in the last half hour, when the day's drop is mostly settled.
    late = bars["minutes_left"].to_numpy() <= 30
    red_day = day_return <= -DROP_SIGMAS * daily_move  # False while iv is NaN
    uptrend = close > trend                            # False while trend is NaN
    entry = late & red_day & uptrend

    signal = np.zeros(len(bars))
    starts = np.flatnonzero(np.r_[True, day_codes[1:] != day_codes[:-1]])
    ends = np.r_[starts[1:], len(bars)]

    hold_until = -1
    for day, (start, end) in enumerate(zip(starts, ends)):
        if day <= hold_until:
            signal[start:end] = 1.0
            continue
        hits = np.flatnonzero(entry[start:end])
        if hits.size:
            signal[start + hits[0]:end] = 1.0
            hold_until = day + HOLD_DAYS

    return pd.Series(signal, index=bars.index)
