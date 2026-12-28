import numpy as np
import pandas as pd

TREND_DAYS = 200     # market trend average
TURN_DAYS = 4        # sessions on each side of the month boundary
BASE_LEVEL = 0.5     # exposure when not boosted
VOL_DAYS = 63        # stock volatility window
VOL_TARGET = 0.30    # annualised volatility at which size is full


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = pd.DatetimeIndex(bars.index)

    # Calendar position from each date alone (weekdays; exchange holidays ignored).
    # The calendar is known in advance, so no later rows are used.
    days = idx.values.astype("datetime64[D]")
    month = days.astype("datetime64[M]")
    month_start = month.astype("datetime64[D]")
    next_start = (month + 1).astype("datetime64[D]")
    one = np.timedelta64(1, "D")

    left_after_today = np.busday_count(days + one, next_start)
    done_through_today = np.busday_count(month_start, days + one)

    # Today's position earns tomorrow's return, so test where tomorrow falls.
    in_window = (left_after_today <= TURN_DAYS) | (done_through_today < TURN_DAYS)

    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(TREND_DAYS, min_periods=TREND_DAYS // 2).mean()
    mkt_up = (mkt >= mkt_avg) | mkt_avg.isna()

    # Full exposure only for a month turn inside a market uptrend.
    boost = in_window & mkt_up.values
    level = pd.Series(np.where(boost, 1.0, BASE_LEVEL), index=bars.index)

    # Stock risk sizing, refreshed on the first session of each month to save costs.
    returns = bars["close"].pct_change()
    vol = returns.rolling(VOL_DAYS, min_periods=VOL_DAYS // 3).std() * np.sqrt(252.0)
    month_num = pd.Series(idx.year * 12 + idx.month, index=bars.index)
    new_month = month_num != month_num.shift(1)
    monthly_vol = vol.where(new_month).ffill()
    size = (VOL_TARGET / monthly_vol).clip(upper=1.0).fillna(BASE_LEVEL)

    return (level * size).clip(0.0, 1.0).fillna(0.0)
