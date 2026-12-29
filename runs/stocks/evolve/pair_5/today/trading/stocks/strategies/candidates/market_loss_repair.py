import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    mkt = bars["mkt_close"].astype(float)
    ret = np.log(mkt).diff()

    # Typical daily move, measured BEFORE the three-day follow-up window,
    # so a fresh shock is not hidden by the volatility it creates.
    vol = ret.rolling(63, min_periods=20).std().shift(3)

    # For a down day at t-3, what SPY did over t-2..t (all known at t).
    follow = ret.rolling(3).sum() / (vol.replace(0.0, np.nan) * np.sqrt(3.0))
    was_down = ret.shift(3) < 0
    events = follow.where(was_down).clip(-3.0, 3.0).dropna()

    # Average over recent down days only (event time, not calendar time).
    repair = events.ewm(halflife=10, min_periods=8).mean()
    repair = repair.reindex(bars.index).ffill()

    # Fully invested when losses are at least mildly won back;
    # flat when they are clearly followed by more losses.
    target = (0.6 + 2.5 * repair).clip(0.0, 1.0)
    target = target.fillna(0.5)

    # Smooth and step in quarters to avoid paying for small wiggles.
    target = target.rolling(3, min_periods=1).mean()
    target = (target * 4.0).round() / 4.0

    return target.clip(0.0, 1.0)
