"""aftershock_calm_condor: After a stock-specific shock, option prices stay nervous while the stock settles into a range. Sell an iron condor once 3 quiet days follow a 2-sigma day; hold it for 10 trading days, letting the long wings cap the risk."""

import numpy as np
import pandas as pd
import math

STRUCTURE = "iron_condor"
DAYS_TO_EXPIRY = 14

SHOCK_SIGMAS = 2.0      # size of the earlier shock, in expected daily moves
CALM_SIGMAS = 1.0       # recent typical daily move is no bigger than expected
CALM_DAYS = 3
SHOCK_WINDOW = 12       # the shock sits in the 12 days before the calm days
HOLD_DAYS = 10          # about the life of the options, so time decay can work


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    dates = bars.index.normalize()
    close = bars["close"].to_numpy(dtype=float)
    iv = bars["iv"].to_numpy(dtype=float)
    minutes_left = bars["minutes_left"].to_numpy(dtype=float)

    day_codes = pd.factorize(dates)[0]
    n = len(bars)
    is_last = np.ones(n, dtype=bool)
    is_last[:-1] = day_codes[1:] != day_codes[:-1]
    day_close = close[is_last]  # only earlier days are ever read from this

    # one decision per day: the first minute within the last hour
    late = np.flatnonzero(minutes_left <= 60)
    _, first = np.unique(day_codes[late], return_index=True)
    decision_rows = late[first]

    out = np.full(n, np.nan)
    held = False
    held_days = 0
    need = CALM_DAYS + SHOCK_WINDOW

    for row in decision_rows:
        d = day_codes[row]
        price = close[row]
        vol = iv[row]

        if held:
            held_days += 1
            if held_days >= HOLD_DAYS:
                held = False
        elif d >= need and np.isfinite(vol) and vol > 0:
            # need past daily closes followed by today's price
            path = np.append(day_close[d - need:d], price)
            rets = path[1:] / path[:-1] - 1.0
            daily_sigma = vol / math.sqrt(252.0)
            recent = rets[-CALM_DAYS:]
            earlier = rets[:-CALM_DAYS]
            shocked = np.max(np.abs(earlier)) > SHOCK_SIGMAS * daily_sigma
            calm = math.sqrt(np.mean(recent ** 2)) < CALM_SIGMAS * daily_sigma
            if shocked and calm:
                held = True
                held_days = 0

        out[row] = 1.0 if held else 0.0

    return pd.Series(out, index=bars.index).ffill().fillna(0.0)
