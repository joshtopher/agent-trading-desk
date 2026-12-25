import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Shared flaw of the last rejects: they assumed a short entry window pays enough
    # to leave capital mostly idle. Here the position is always on; breaks only tilt it.
    close = bars["close"]
    mkt = bars["mkt_close"]

    ret = close.pct_change()
    vol = ret.rolling(42, min_periods=10).std()
    vol = vol.clip(lower=0.005)

    # Range breaks, judged against the range that ended the day before.
    prior_high = close.shift(1).rolling(21, min_periods=21).max()
    prior_low = close.shift(1).rolling(21, min_periods=21).min()
    up = close > prior_high
    down = close < prior_low

    # Return against SPY over the 10 days ending today, in units of the
    # volatility known when that 10-day window began. Only past rows are used.
    horizon = 10
    excess = np.log(close / close.shift(horizon)) - np.log(mkt / mkt.shift(horizon))
    scaled = (excess / (vol.shift(horizon) * np.sqrt(horizon))).clip(-3.0, 3.0)

    def record(event: pd.Series) -> pd.Series:
        # Outcomes of breaks that happened exactly `horizon` days ago are now known.
        done = event.astype(float).shift(horizon).fillna(0.0)
        done = done.where(scaled.notna(), 0.0)
        outcome = scaled.fillna(0.0) * done
        total = outcome.rolling(756, min_periods=1).sum()
        count = done.rolling(756, min_periods=1).sum()
        # Shrink toward zero so a handful of events cannot dominate.
        return total / (count + 15.0)

    up_record = record(up)
    down_record = record(down)

    # Which kind of break happened most recently (kept for up to 21 days).
    state = pd.Series(np.nan, index=bars.index)
    state[up] = 1.0
    state[down] = -1.0
    state = state.ffill(limit=21).fillna(0.0)

    score = pd.Series(0.0, index=bars.index)
    score = score.mask(state > 0, up_record)
    score = score.mask(state < 0, down_record)
    score = score.fillna(0.0)

    tilt = 0.62 + 0.38 * np.tanh(5.0 * score)

    # Volatility-scaled size, about 16% annualised per name at most.
    size = (0.01 / vol).clip(upper=1.0)

    position = (size * tilt).rolling(4, min_periods=1).mean()
    position = (position * 20).round() / 20
    return position.fillna(0.0).clip(0.0, 1.0)
