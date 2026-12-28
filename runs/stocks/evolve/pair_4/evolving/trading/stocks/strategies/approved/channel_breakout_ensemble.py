import numpy as np
import pandas as pd


def _channel_state(close, entry, exit_):
    # Channels use only closes before today; today's close is tested against them.
    upper = close.shift(1).rolling(entry, min_periods=entry // 2).max()
    lower = close.shift(1).rolling(exit_, min_periods=exit_ // 2).min()
    event = pd.Series(np.nan, index=close.index)
    event[close > upper] = 1.0
    event[close < lower] = 0.0
    return event.ffill().fillna(0.0)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Three breakout speeds, so no single lookback decides the position.
    trend = (
        _channel_state(close, 50, 25)
        + _channel_state(close, 100, 50)
        + _channel_state(close, 200, 100)
    ) / 3.0

    # Smaller positions in stocks with large daily swings.
    vol = close.pct_change().rolling(63, min_periods=21).std() * np.sqrt(252)
    size = (0.28 / vol).clip(lower=0.25, upper=1.0).fillna(0.5)

    # Breakouts fail more often when the market itself is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(1.0, index=bars.index)
    regime[mkt < mkt_avg] = 0.6

    target = (trend * size * regime).clip(0.0, 1.0).fillna(0.0)

    # Ignore small changes to keep turnover and costs low; full exits always pass.
    out = np.zeros(len(target))
    held = 0.0
    for i, want in enumerate(target.to_numpy()):
        if want == 0.0 or abs(want - held) >= 0.15:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index)
