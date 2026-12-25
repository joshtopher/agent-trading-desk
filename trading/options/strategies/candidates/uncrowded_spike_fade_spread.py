"""uncrowded_spike_fade_spread: A 3-day jump far beyond SPY's, on ordinary volume, is more likely price pressure than real news and tends to partly give back. Once the stock first lags SPY, buy a put spread late in the day and hold about four days."""

import numpy as np
import pandas as pd

# Premise: mean reversion (not persistence). A large stock-specific rally that
# did not draw unusual volume lacks broad new demand and tends to fade. Do not
# step in front of it: wait for the next day to show the buying has stalled.
STRUCTURE = "bear_put_spread"
DAYS_TO_EXPIRY = 14


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    dates = bars.index.normalize()
    cum_volume = bars["volume"].groupby(dates).cumsum()

    # One decision per day: the first minute with 30 or fewer minutes left.
    late = (bars["minutes_left"] <= 30).to_numpy()
    late_pos = np.flatnonzero(late)
    first = ~pd.Index(dates[late_pos]).duplicated()
    pos = late_pos[first]

    price = pd.Series(bars["close"].to_numpy()[pos])
    market = pd.Series(bars["mkt_close"].to_numpy()[pos])
    volume = pd.Series(cum_volume.to_numpy()[pos])
    iv = pd.Series(bars["iv"].to_numpy()[pos])

    # 3-day move of the stock beyond the market's
    excess = (price / price.shift(3) - 1.0) - (market / market.shift(3) - 1.0)
    expected = iv * np.sqrt(3.0 / 252.0)

    # volume over those 3 days against the 12 days before them (same time of day)
    recent_volume = volume.rolling(3).mean()
    normal_volume = volume.shift(3).rolling(12).mean()

    jumped = (excess > expected) & (recent_volume < 1.2 * normal_volume)

    # the jump stood as of yesterday, and today the stock lags the market
    today = price.pct_change() - market.pct_change()
    trigger = jumped.shift(1, fill_value=False) & (today < 0)

    # hold for four sessions after the latest trigger
    state = trigger.astype(float).rolling(4, min_periods=1).max()

    signal = np.full(len(bars), np.nan)
    signal[pos] = state.to_numpy()
    return pd.Series(signal, index=bars.index).ffill().fillna(0.0)
