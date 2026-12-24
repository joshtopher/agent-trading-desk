"""bear_rally_fade_spread: In a weak market (SPY below its 10-day average), a sharp 2-day stock bounce tends to be short covering that fades. Buy a put spread once the fade shows (the next day is down late in the session) and hold 5 days."""

import numpy as np
import pandas as pd

STRUCTURE = "bear_put_spread"
DAYS_TO_EXPIRY = 14

HOLD_DAYS = 5
BOUNCE = 0.5  # size of the 2-day rise, in expected 2-day moves
MARKET_DAYS = 10
DECIDE_MINUTES_LEFT = 30


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = bars.index.normalize()
    daynum = pd.Series(pd.factorize(day)[0], index=bars.index)

    def per_minute(daily: pd.Series) -> pd.Series:
        return pd.Series(daily.reindex(day).to_numpy(), index=bars.index)

    # On each day's row these are yesterday's closes, so only finished days are used
    close_1 = bars["prev_close"].groupby(day).first()
    close_3 = close_1.shift(2)
    spy_1 = bars["mkt_close"].groupby(day).last().shift(1)
    spy_avg = spy_1.shift(1).rolling(MARKET_DAYS).mean()

    # The setup, as of yesterday's close: a sharp 2-day bounce in a weak market
    rise = per_minute(close_1 / close_3 - 1.0)
    bounced = rise > BOUNCE * bars["iv"] * np.sqrt(2.0 / 252.0)
    weak_market = per_minute(spy_1 < spy_avg).fillna(False).astype(bool)

    # The entry: late today the stock is below yesterday's close, so the fade has begun
    late = bars["minutes_left"] <= DECIDE_MINUTES_LEFT
    fading = bars["close"] < bars["prev_close"]

    trigger = bounced & weak_market & fading & late

    last_trigger = daynum.where(trigger).ffill()
    age = daynum - last_trigger

    hold = (age < HOLD_DAYS) | ((age == HOLD_DAYS) & ~late)
    return hold.astype(float)
