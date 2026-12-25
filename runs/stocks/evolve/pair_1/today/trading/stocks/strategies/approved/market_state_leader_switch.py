import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: stay invested all the time and let the market's long-run state
    # decide which kind of stock gets the larger position.
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Volatility-scaled core holding
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    base = (0.13 / vol.replace(0.0, np.nan)).clip(upper=0.8)

    # Market state from -1 (SPY well down on the year) to +1 (well up).
    # Neutral until a full year of history exists.
    mkt_year = mkt / mkt.shift(252) - 1.0
    state = (mkt_year / 0.08).clip(-1.0, 1.0).fillna(0.0)

    # Leadership: medium-term rank against the other stocks, centred on zero
    rank_63 = bars["xs_rank_63"].fillna(0.5)
    rank_126 = bars["xs_rank_126"].fillna(0.5)
    lead = (0.5 * (rank_63 + rank_126) - 0.5).rolling(10, min_periods=1).mean()

    # Positive state favours leaders, negative state favours laggards
    tilt = 1.0 + 1.4 * state * lead

    position = (base * tilt).clip(0.0, 1.0).fillna(0.0)

    # Coarse steps keep turnover and costs low
    position = (position * 10.0).round() / 10.0
    return position.clip(0.0, 1.0)
