import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # The last three rejects relied on short, narrow timing windows.
    # This one holds persistent peer leaders for long stretches instead.
    close = bars["close"]

    # Peer standing over 6 and 3 months, smoothed so one noisy day cannot flip it.
    rank = 0.6 * bars["xs_rank_126"] + 0.4 * bars["xs_rank_63"]
    score = rank.rolling(10, min_periods=10).mean()

    # Hysteresis: join in the upper half, leave only after falling into the bottom third.
    held = np.zeros(len(bars))
    state = 0.0
    for i, value in enumerate(score.to_numpy()):
        if np.isnan(value):
            state = 0.0
        elif value >= 0.50:
            state = 1.0
        elif value < 0.33:
            state = 0.0
        held[i] = state
    held = pd.Series(held, index=bars.index)

    # Inverse-volatility sizing: calmer leaders get more capital.
    returns = close.pct_change()
    vol = returns.rolling(63, min_periods=40).std() * np.sqrt(252)
    size = (0.22 / vol).clip(upper=1.0)

    # Momentum tends to crash in weak, turbulent markets, so cut exposure there.
    mkt = bars["mkt_close"]
    mkt_long = mkt.rolling(150, min_periods=100).mean()
    mkt_ret = mkt.pct_change()
    fast_vol = mkt_ret.rolling(20, min_periods=20).std()
    slow_vol = mkt_ret.rolling(252, min_periods=100).std()

    regime = pd.Series(1.0, index=bars.index)
    regime = regime.mask(mkt < mkt_long, 0.6)
    regime = regime.mask((mkt < mkt_long) & (fast_vol > slow_vol), 0.3)

    raw = (held * size * regime).fillna(0.0)

    # Move the position only when the target changes materially, to save costs.
    out = np.zeros(len(bars))
    position = 0.0
    for i, target in enumerate(raw.to_numpy()):
        if target == 0.0 or abs(target - position) >= 0.15:
            position = target
        out[i] = position

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
