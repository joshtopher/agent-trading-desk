import numpy as np
import pandas as pd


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

    turn = (day_of_month <= 3) | (days_left <= 4)
    month_number = month.astype(int) % 12 + 1
    winter = (month_number >= 11) | (month_number <= 4)

    base = np.where(turn, 1.0, np.where(winter, 0.5, 0.0))
    signal = pd.Series(base, index=bars.index)

    # Market state: scale down (not off) when SPY is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    healthy = pd.Series(np.where(mkt < mkt_avg, 0.35, 1.0), index=bars.index)

    # Coarse volatility sizing, in quarter steps to avoid small trades.
    returns = bars["close"].pct_change()
    vol = returns.rolling(63, min_periods=42).std() * np.sqrt(252)
    size = (0.30 / vol).clip(upper=1.0)
    size = (size * 4).round() / 4

    out = signal * healthy * size
    return out.fillna(0.0).clip(0.0, 1.0)
