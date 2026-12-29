import numpy as np
import pandas as pd

TURN_DAYS = 3      # trading days at each end of the month held at full weight
REDUCED = 0.75     # weight outside the turn, and multiplier in a weak market
MARKET_DAYS = 200
VOL_DAYS = 63
TARGET_VOL = 0.30


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # The position decided on day t is held over the next session, so classify
    # that session by the calendar alone (no future rows are needed).
    today = bars.index.values.astype("datetime64[D]")
    nxt = np.busday_offset(today + np.timedelta64(1, "D"), 0, roll="forward")

    month = nxt.astype("datetime64[M]")
    month_start = month.astype("datetime64[D]")
    month_end = (month + np.timedelta64(1, "M")).astype("datetime64[D]")

    day_of_month = np.busday_count(month_start, nxt) + 1
    days_left = np.busday_count(nxt, month_end)  # includes the next session

    turn = (day_of_month <= TURN_DAYS) | (days_left <= TURN_DAYS)
    signal = pd.Series(np.where(turn, 1.0, REDUCED), index=bars.index)

    # Market state: scale down (not off) when SPY is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(MARKET_DAYS, min_periods=MARKET_DAYS // 2).mean()
    healthy = pd.Series(np.where(mkt < mkt_avg, REDUCED, 1.0), index=bars.index)

    # Coarse volatility sizing, in quarter steps to avoid small trades.
    returns = bars["close"].pct_change()
    vol = returns.rolling(VOL_DAYS, min_periods=VOL_DAYS * 2 // 3).std() * np.sqrt(252)
    size = (TARGET_VOL / vol).clip(upper=1.0)
    size = (size * 4).round() / 4

    out = signal * healthy * size
    return out.fillna(0.0).clip(0.0, 1.0)
