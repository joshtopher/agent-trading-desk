import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    logp = np.log(close)
    daily = logp.diff()

    # Volatility-sized core that is always held
    vol = daily.rolling(63, min_periods=20).std() * np.sqrt(252)
    core = (0.18 / vol).clip(0.20, 0.75).fillna(0.35)

    # Own 3-month move, in units of its own volatility
    move = logp.diff(63) / (vol * np.sqrt(63 / 252))
    move = move.replace([np.inf, -np.inf], np.nan).clip(-3, 3)

    # Track record: did the move known 21 days ago predict the 21 days since?
    # Both sides of every pair are complete by day t.
    past_move = move.shift(21)
    since = logp.diff(21) / (vol.shift(21) * np.sqrt(21 / 252))
    since = since.replace([np.inf, -np.inf], np.nan).clip(-3, 3)
    record = past_move.rolling(756, min_periods=252).corr(since)
    record = record.replace([np.inf, -np.inf], np.nan).clip(-1, 1).fillna(0.0)

    # Weak records are mostly noise; fall back on a mild belief in persistence
    belief = np.tanh(4.0 * (record + 0.05))

    # Lean with the move where it has persisted, against it where it has reversed
    lean = belief * np.tanh(move.fillna(0.0))
    tilt = (1.0 + 0.6 * lean).rolling(5, min_periods=1).mean()

    # Market guard with a band to avoid flip-flopping around the average
    mkt = bars["mkt_close"]
    ratio = mkt / mkt.rolling(200, min_periods=100).mean()
    state = pd.Series(np.nan, index=bars.index)
    state[ratio > 1.01] = 1.0
    state[ratio < 0.98] = 0.6
    guard = state.ffill().fillna(1.0)

    target = (core * tilt * guard).clip(0.0, 1.0)
    # Coarse steps keep turnover and costs low
    target = (target * 10).round() / 10
    return target.fillna(0.0)
