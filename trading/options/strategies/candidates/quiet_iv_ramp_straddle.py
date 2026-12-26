"""quiet_iv_ramp_straddle: IV climbing for two weeks while the stock barely moves suggests the market is bracing for a dated event not yet in the price. Buy a 30-day straddle for the IV ramp and the jump; leave once IV deflates."""

import numpy as np
import pandas as pd

STRUCTURE = "straddle"
DAYS_TO_EXPIRY = 30


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # One decision per day, taken 30 minutes before the close.
    late = bars.loc[bars["minutes_left"] <= 30, ["close", "iv", "iv_rank"]]
    snap = late[~late.index.normalize().duplicated()]

    close = snap["close"]
    iv = snap["iv"]

    # Implied volatility has climbed over two weeks...
    ramp = iv / iv.shift(10) >= 1.10
    # ...but the stock has gone almost nowhere compared with what IV implied.
    expected_move = iv.shift(10) * np.sqrt(10.0 / 252.0)
    quiet = (close / close.shift(10) - 1.0).abs() <= 0.6 * expected_move
    # Do not pay for options already near their yearly extreme.
    affordable = snap["iv_rank"] <= 0.85

    entry = (ramp & quiet & affordable).astype(float)

    # Hold up to 8 trading days after the latest qualifying day.
    held = entry.rolling(8, min_periods=1).max()

    # IV dropping sharply from its recent high means the event has passed.
    deflated = iv < 0.90 * iv.rolling(5, min_periods=1).max()
    held = held.where(~deflated, 0.0)

    signal = held.reindex(bars.index).ffill().fillna(0.0)
    return signal.astype(float)
