"""self_learned_move_response: Stocks differ: some continue after a big 5-day move, others reverse. Learn each stock's habit from its own past 2 years, and in a bull market go long for 5 days only after a move whose direction has tended to be followed by gains."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    daily = close.pct_change()
    vol = daily.rolling(60, min_periods=40).std()

    horizon = 5
    ret_h = close / close.shift(horizon) - 1.0
    # Size of the latest 5-day move in units of the stock's own volatility
    move = ret_h / (vol * np.sqrt(horizon)).replace(0.0, np.nan)

    # What happened after earlier moves: the move seen `horizon` days ago,
    # paired with the return realised since then (fully known today).
    past_move = move.shift(horizon)
    big = past_move.abs() > 0.75

    def habit(mask):
        # t-statistic of the 5-day return that followed big moves of one direction,
        # in excess of the stock's ordinary 5-day return over the same window
        base = ret_h.rolling(504, min_periods=252).mean()
        excess = (ret_h - base).where(mask)
        roll = excess.rolling(504, min_periods=30)
        # overlapping windows: deflate the sample size by the horizon
        n_eff = roll.count() / horizon
        return roll.mean() / roll.std().replace(0.0, np.nan) * np.sqrt(n_eff)

    after_up = habit(big & (past_move > 0))
    after_down = habit(big & (past_move < 0))

    continuation = (move > 0.75) & (after_up > 0.5)
    reversal = (move < -0.75) & (after_down > 0.5)

    market = bars["mkt_close"]
    bull = market > market.rolling(200, min_periods=200).mean()

    entry = ((continuation | reversal) & bull).astype(float)
    held = entry.rolling(horizon, min_periods=1).max()

    # Smaller positions in very volatile names (2% daily vol = full size)
    size = (0.02 / vol.replace(0.0, np.nan)).clip(upper=1.0)
    # Fix the size at entry so it does not churn during the hold
    entry_size = size.where(entry > 0).ffill(limit=horizon - 1)

    signal = (held * entry_size).fillna(0.0).clip(0.0, 1.0)
    return signal.reindex(bars.index)
