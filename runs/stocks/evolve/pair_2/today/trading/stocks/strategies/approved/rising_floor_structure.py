import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    block = 21

    floor = bars["low"].rolling(block, min_periods=block).min()
    ceiling = bars["high"].rolling(block, min_periods=block).max()

    # Compare successive non-overlapping months; recent steps count more.
    weights = [6, 5, 4, 3, 2, 1]
    structure = pd.Series(0.0, index=bars.index)
    for k, w in enumerate(weights):
        near = k * block
        far = (k + 1) * block
        floor_step = np.sign(floor.shift(near) - floor.shift(far)).fillna(0.0)
        ceil_step = np.sign(ceiling.shift(near) - ceiling.shift(far)).fillna(0.0)
        # Floors carry more weight: they show where buyers stepped in.
        structure += w * (0.65 * floor_step + 0.35 * ceil_step)
    structure = structure / sum(weights)

    base = (0.55 + 0.45 * structure).clip(0.1, 1.0)

    # Size by the stock's own risk.
    vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    risk = (0.25 / vol).clip(0.3, 1.0).fillna(0.5)

    # Trim when the market is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=60).mean()
    market = pd.Series(np.where(mkt < mkt_avg, 0.6, 1.0), index=bars.index)

    target = (base * risk * market).rolling(5, min_periods=1).mean()

    # Coarse steps keep turnover and costs low.
    target = (target * 10).round() / 10
    return target.fillna(0.0).clip(0.0, 1.0)
