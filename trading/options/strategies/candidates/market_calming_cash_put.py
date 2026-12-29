"""market_calming_cash_put: Put premiums stay nervous after turbulence, even once SPY's daily swings have shrunk. Sell a cash-secured put in a fortnightly cycle when SPY's 5-day volatility is below its 18-day level, and leave if turbulence returns."""

import numpy as np
import pandas as pd

STRUCTURE = "cash_secured_put"
DAYS_TO_EXPIRY = 9


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    stamps = bars.index
    if stamps.tz is not None:
        stamps = stamps.tz_localize(None)
    day = stamps.normalize()

    # SPY's daily closes; everything used today is shifted to end yesterday
    spy_close = bars["mkt_close"].groupby(day).last()
    ret = np.log(spy_close / spy_close.shift(1))
    short_vol = ret.rolling(5).std().shift(1)
    long_vol = ret.rolling(18).std().shift(1)
    ratio = short_vol / long_vol

    days = spy_close.index
    block = pd.Series((days - pd.Timestamp("2018-01-01")).days // 14, index=days)
    first_of_block = block != block.shift(1)

    # one cycle per two weeks: flat on its first day, enter once the market is calm,
    # leave only if turbulence clearly returns
    raw = pd.Series(np.nan, index=days)
    raw[ratio < 0.9] = 1.0
    raw[ratio > 1.35] = 0.0
    raw[first_of_block] = 0.0
    state = raw.groupby(block).ffill().fillna(0.0)
    previous = state.shift(1).fillna(0.0)

    today_value = state.reindex(day).to_numpy()
    earlier_value = previous.reindex(day).to_numpy()

    # act after 10:00, when option quotes have settled
    settled = bars["minutes_left"].to_numpy() <= 360
    signal = np.where(settled, today_value, earlier_value)
    return pd.Series(signal, index=bars.index, dtype=float)
