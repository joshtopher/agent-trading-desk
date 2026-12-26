import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    dates = pd.DatetimeIndex(bars.index)
    day = dates.values.astype("datetime64[D]")
    quarter = dates.to_period("Q")
    q_start = quarter.start_time.values.astype("datetime64[D]")
    q_end = quarter.end_time.values.astype("datetime64[D]")
    one = np.timedelta64(1, "D")

    # Weekday calendar only, so no future bars are needed.
    elapsed = np.busday_count(q_start, day + one)  # through today
    left = np.busday_count(day + one, q_end + one)  # after today
    month = dates.month.to_numpy()

    # Windows describe the NEXT day, which is when the position is held.
    into_end = (left >= 1) & (left <= 10)
    just_after = (left == 0) | (elapsed <= 9)
    turn_of_year = ((month == 12) & (left <= 5)) | ((month == 1) & (left > 0))

    # Tilt runs from -1 to 1; a missing rank means no lean.
    quarter_tilt = (2.0 * bars["xs_rank_63"].fillna(0.5) - 1.0).to_numpy()
    long_tilt = (2.0 * bars["xs_rank_126"].fillna(0.5) - 1.0).to_numpy()

    tilt = np.select(
        [turn_of_year, just_after, into_end],
        [-long_tilt, -quarter_tilt, quarter_tilt],
        default=0.0,
    )

    # Risk sizing: scale down when recent volatility is above 15% a year.
    vol = bars["close"].pct_change().rolling(20).std() * np.sqrt(252)
    size = (0.15 / vol).clip(upper=1.0)

    position = size * (0.6 + 0.4 * tilt)
    return position.fillna(0.0).clip(0.0, 1.0)
