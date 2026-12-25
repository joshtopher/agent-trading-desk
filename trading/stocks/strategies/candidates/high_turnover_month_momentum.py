"""high_turnover_month_momentum: One-month winners on unusually heavy turnover tend to continue, while quiet-volume moves tend to reverse, as heavy trading marks news still being absorbed.
Hold such winners about three weeks in a bull market, sized down when volatile."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"].astype(float)
    mkt = bars["mkt_close"]

    # One-month move, strong both in absolute terms and against peers
    ret_21 = close / close.shift(21) - 1.0
    winner = (ret_21 > 0) & (bars["xs_rank_21"] >= 0.75)

    # Turnover over the same month versus the stock's own past year
    month_vol = volume.rolling(21, min_periods=21).mean()
    usual_vol = volume.rolling(252, min_periods=200).median()
    heavy = month_vol > 1.2 * usual_vol

    # Market in a long-term uptrend
    bull = mkt > mkt.rolling(200, min_periods=200).mean()

    entry = winner & heavy & bull

    # Size is set on qualifying days from the stock's own volatility
    daily_vol = close.pct_change().rolling(63, min_periods=40).std()
    size = (0.015 / daily_vol.replace(0.0, np.nan)).clip(upper=1.0)
    size = (size * 4).round() / 4  # coarse steps avoid tiny rebalances

    # Hold for 15 sessions after the last qualifying day
    position = size.where(entry).ffill(limit=15).fillna(0.0)

    # Step aside when the market trend breaks
    position = position.where(bull, 0.0)

    return position.clip(0.0, 1.0)
