import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Shared assumption dropped from recent rejections: that one fixed reading of
    # price or date behaviour applies equally to every stock. Here each stock's own
    # history decides whether its recent move is followed or faded.
    close = bars["close"].astype(float)
    logp = np.log(close)
    ret = logp.diff()

    # Slow volatility, used to put moves from calm and wild periods on one scale.
    vol = ret.rolling(126, min_periods=40).std().clip(lower=0.004)

    # Current 3-month move in noise units.
    move = (logp - logp.shift(63)) / (vol * math.sqrt(63))
    move = move.clip(-2.5, 2.5)

    # Completed experiments only: the move as it stood 21 days ago, and what
    # happened over the 21 days from then to today.
    then_move = move.shift(21)
    after = (logp - logp.shift(21)) / (vol.shift(21) * math.sqrt(21))
    after = after.clip(-3.0, 3.0)

    # Positive: this stock has tended to trend. Negative: it has tended to revert.
    habit = then_move.rolling(756, min_periods=252).corr(after)
    habit = habit.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-0.5, 0.5)

    tilt = np.tanh(4.0 * habit * move.fillna(0.0))
    score = 0.62 + 0.38 * tilt

    # Less money in names that are wild right now.
    ann_vol = ret.rolling(42, min_periods=20).std() * math.sqrt(252)
    size = (0.26 / ann_vol.clip(lower=0.05)).clip(upper=1.0).fillna(0.5)

    # Trim when the whole market is weak, to protect the account from deep falls.
    mkt = bars["mkt_close"].astype(float)
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    mkt_ret = mkt.pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=10).std() * math.sqrt(252)
    trim = pd.Series(1.0, index=bars.index)
    trim[mkt < mkt_avg] = 0.7
    trim = trim * (0.20 / mkt_vol.clip(lower=0.05)).clip(lower=0.5, upper=1.0).fillna(1.0)

    target = (score * size * trim).clip(0.0, 1.0).fillna(0.0)

    # No-trade band: only move when the target has drifted meaningfully.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i in range(len(values)):
        if abs(values[i] - held) >= 0.15:
            held = values[i]
        out[i] = held

    return pd.Series(out, index=bars.index)
