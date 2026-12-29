import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    volume = bars["volume"].astype(float)
    mkt = bars["mkt_close"].astype(float)

    ret = close.pct_change()
    excess = ret - mkt.pct_change()

    # Baselines exclude today, so the event day does not dilute its own surprise.
    excess_vol = excess.rolling(60, min_periods=40).std().shift(1)
    usual_volume = volume.rolling(60, min_periods=40).median().shift(1)

    day_range = (high - low).replace(0.0, np.nan)
    close_location = (close - low) / day_range

    event = (
        (excess > 2.0 * excess_vol)
        & (ret > 0.03)
        & (volume > 1.7 * usual_volume)
        & (close_location > 0.5)
    )

    # Position size is set from the stock's volatility at entry and then held.
    daily_vol = ret.rolling(60, min_periods=40).std()
    size = (0.022 / daily_vol).clip(upper=1.0)

    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    weak_market = (mkt < mkt_avg).to_numpy()

    event_arr = event.to_numpy()
    close_arr = close.to_numpy()
    size_arr = size.to_numpy()

    hold_days = 63
    out = np.zeros(len(bars))
    days_left = 0
    held_size = 0.0
    floor = 0.0

    for i in range(len(bars)):
        if event_arr[i] and i > 0 and np.isfinite(size_arr[i]):
            # A new piece of good news restarts the clock.
            days_left = hold_days
            held_size = size_arr[i]
            floor = close_arr[i - 1]
        elif days_left > 0:
            days_left -= 1
            if close_arr[i] < floor:
                days_left = 0

        if days_left > 0:
            out[i] = held_size * (0.5 if weak_market[i] else 1.0)

    return pd.Series(out, index=bars.index).fillna(0.0).clip(0.0, 1.0)
