import numpy as np
import pandas as pd


def _channel_state(close, entry_days, exit_days):
    """1 after a close above the prior entry_days high, 0 after a close below the prior exit_days low."""
    upper = close.shift(1).rolling(entry_days, min_periods=entry_days).max()
    lower = close.shift(1).rolling(exit_days, min_periods=exit_days).min()

    event = pd.Series(np.nan, index=close.index)
    event[close > upper] = 1.0
    event[close < lower] = 0.0
    return event.ffill().fillna(0.0)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Three horizons, so no single lookback decides the position.
    breadth = (
        _channel_state(close, 20, 10)
        + _channel_state(close, 55, 25)
        + _channel_state(close, 120, 60)
    ) / 3.0

    # Inverse-volatility sizing: calm names get more capital, wild ones less.
    returns = close.pct_change()
    vol = returns.rolling(60, min_periods=20).std() * np.sqrt(252)
    size = (0.22 / vol).clip(upper=1.0)

    # Breakouts fail more often in a falling market.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=50).mean()
    regime = pd.Series(np.where(mkt < mkt_avg, 0.35, 1.0), index=bars.index)

    position = (breadth * size * regime).fillna(0.0)

    # Trade in coarse steps to avoid paying costs for tiny resizes.
    position = (position * 8.0).round() / 8.0
    return position.clip(0.0, 1.0)
