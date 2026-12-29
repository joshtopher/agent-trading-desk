import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # The signal on day t earns the return of the next session. The next weekday
    # and the third Friday of its month are fixed by the calendar, so both are
    # known on day t without looking at any later row.
    days = bars.index.values.astype("datetime64[D]")
    nxt = np.busday_offset(days, 1, roll="backward")

    first = nxt.astype("datetime64[M]").astype("datetime64[D]")
    third_friday = np.busday_offset(first, 2, roll="forward", weekmask="Fri")
    gap = (nxt - third_friday).astype(int)

    expiry_week = (gap >= -4) & (gap <= 0)
    week_after = (gap >= 3) & (gap <= 7)

    tilt = np.where(expiry_week, 1.0, np.where(week_after, 0.5, 0.75))

    # Plain risk sizing so that turbulent names and periods carry less money.
    # Coarse steps keep it from trading on small changes.
    vol = close.pct_change().rolling(42, min_periods=21).std() * np.sqrt(252)
    size = (0.25 / vol).clip(lower=0.25, upper=1.0)
    size = (size * 5).round() / 5

    position = pd.Series(tilt, index=bars.index) * size
    return position.fillna(0.0).clip(0.0, 1.0)
