import numpy as np
import pandas as pd


def _capture(ret, mkt_ret, mask, window):
    """Stock's summed return divided by the market's, over the masked days only."""
    stock = ret.where(mask, 0.0).rolling(window, min_periods=window // 2).sum()
    market = mkt_ret.where(mask, 0.0).rolling(window, min_periods=window // 2).sum()
    return stock / market.where(market.abs() > 1e-6)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()
    mkt_ret = mkt.pct_change()

    up = mkt_ret > 0
    down = mkt_ret < 0

    # Blend a half-year and a full-year view so one episode does not dominate.
    spread_fast = _capture(ret, mkt_ret, up, 126) - _capture(ret, mkt_ret, down, 126)
    spread_slow = _capture(ret, mkt_ret, up, 252) - _capture(ret, mkt_ret, down, 252)
    spread = 0.5 * spread_fast + 0.5 * spread_slow.fillna(spread_fast)
    spread = spread.ewm(span=10, adjust=False).mean().fillna(0.0)

    size = (0.55 + 1.5 * spread).clip(0.15, 1.0)

    # Smaller positions in volatile names.
    vol = ret.rolling(42, min_periods=20).std()
    vol_scale = (0.018 / vol).clip(0.3, 1.0).fillna(0.6)

    # Trim when the market is below its long average.
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    market_scale = pd.Series(np.where(mkt < mkt_avg, 0.6, 1.0), index=bars.index)

    target = (size * vol_scale * market_scale).clip(0.0, 1.0).to_numpy()

    # Only move when the target has drifted enough, to limit costs.
    position = np.zeros(len(target))
    held = 0.0
    for i, value in enumerate(target):
        if np.isfinite(value) and abs(value - held) >= 0.12:
            held = float(value)
        position[i] = held

    return pd.Series(position, index=bars.index).clip(0.0, 1.0)
