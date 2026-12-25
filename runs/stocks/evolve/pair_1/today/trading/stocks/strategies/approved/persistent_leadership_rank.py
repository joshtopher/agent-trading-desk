import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # The shared flaw in recent rejects was sitting mostly flat and waiting for
    # a short-lived event. This holds a broad book continuously instead.

    # Persistence of leadership: average monthly-return rank over half a year.
    # A single jump lifts it for only about a month, so steady winners score best.
    persistence = bars["xs_rank_21"].rolling(126, min_periods=63).mean()
    # Longer-horizon rank, smoothed to limit churn.
    strength = bars["xs_rank_126"].rolling(21, min_periods=5).mean()
    score = 0.6 * persistence + 0.4 * strength.fillna(persistence)

    # Gradual ramp: laggards are flat, clear leaders get full weight.
    leader = ((score - 0.40) / 0.20).clip(0.0, 1.0)

    # Volatility-scaled size per stock.
    vol = close.pct_change().rolling(42, min_periods=21).std() * np.sqrt(252)
    size = (0.25 / vol).clip(upper=1.0)

    # Momentum tends to crash in turbulent markets, so shrink exposure then.
    mkt_vol = mkt.pct_change().rolling(21, min_periods=10).std() * np.sqrt(252)
    calm = (0.15 / mkt_vol).clip(lower=0.3, upper=1.0)
    long_avg = mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(mkt < long_avg, 0.6, 1.0), index=bars.index)

    target = leader * size * calm * regime
    # Coarse steps so small wiggles do not cause trading.
    target = (target * 10).round() / 10
    return target.fillna(0.0).clip(0.0, 1.0)
