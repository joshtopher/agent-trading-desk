import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Share of each session's high-low travel that survives from open to close
    # (direction ignored). Summed over a quarter so quiet days weigh less.
    travel = (bars["high"] - bars["low"]).clip(lower=0) / close
    kept = (close - bars["open"]).abs() / close
    kept = np.minimum(kept, travel)
    share = kept.rolling(63, min_periods=42).sum() / travel.rolling(
        63, min_periods=42
    ).sum().replace(0, np.nan)

    # Two views of the same trait: the absolute level (comparable across stocks,
    # since it is a unit-free ratio) and the stock's standing against its own year.
    level = ((share - 0.48) / 0.10).clip(-1, 1)
    mean = share.rolling(252, min_periods=126).mean()
    std = share.rolling(252, min_periods=126).std().replace(0, np.nan)
    own = ((share - mean) / std / 1.5).clip(-1, 1)
    tilt = (0.6 * level.fillna(0.0) + 0.4 * own.fillna(0.0)).clip(-1, 1)

    base = 0.60 + 0.35 * tilt

    # Lighter in wild names.
    vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.28 / vol.replace(0, np.nan)).clip(upper=1.0).fillna(0.6)

    # Trim while the market is below its long average or unusually turbulent.
    mkt = bars["mkt_close"]
    below = mkt < mkt.rolling(200, min_periods=100).mean()
    mkt_ret = mkt.pct_change()
    fast = mkt_ret.rolling(21, min_periods=15).std()
    slow = mkt_ret.rolling(252, min_periods=100).std()
    stressed = fast > 1.4 * slow
    market_scale = pd.Series(1.0, index=bars.index)
    market_scale[below] = 0.65
    market_scale[stressed] = market_scale[stressed] * 0.7

    target = (base * vol_scale * market_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band: move only when the target has drifted far enough.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if abs(want - held) >= 0.10:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index)
