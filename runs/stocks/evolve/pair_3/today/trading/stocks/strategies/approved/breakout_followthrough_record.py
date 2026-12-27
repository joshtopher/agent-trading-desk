import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"].ffill()

    # A breakout is a close above the prior 20 closes.
    breakout = close > close.shift(1).rolling(20, min_periods=20).max()

    # Outcome of the breakout made 10 days ago, known only today:
    # the stock's 10-day return since then, minus the market's.
    horizon = 10
    excess = close.pct_change(horizon, fill_method=None) - mkt.pct_change(horizon, fill_method=None)
    had_breakout = breakout.shift(horizon, fill_value=False).astype(bool)
    outcome = excess.where(had_breakout)

    # Two years of completed outcomes for this stock.
    window = outcome.rolling(504, min_periods=8)
    mean = window.mean()
    std = window.std()
    count = window.count()

    # Shrunk t-like score. Breakouts cluster and their windows overlap,
    # so the sample size is discounted.
    effective = count / 3.0
    t_stat = mean / std.replace(0.0, np.nan) * np.sqrt(effective)
    # SPY has no excess return against itself, so it stays neutral.
    score = (0.5 + 0.35 * t_stat).clip(0.0, 1.0).fillna(0.5)

    base = 0.2 + 0.8 * score

    # Risk control: lighter for volatile names and when the market is weak.
    ret = close.pct_change(fill_method=None)
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.28 / vol.replace(0.0, np.nan)).clip(0.35, 1.0).fillna(0.5)

    trend = mkt.rolling(200, min_periods=100).mean()
    market_scale = pd.Series(np.where(mkt < trend, 0.55, 1.0), index=bars.index)

    target = (base * vol_scale * market_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to limit costs.
    values = target.to_numpy(dtype=float)
    held = np.zeros(len(values))
    position = 0.0
    for i, want in enumerate(values):
        if abs(want - position) >= 0.12:
            position = want
        held[i] = position

    return pd.Series(held, index=bars.index)
