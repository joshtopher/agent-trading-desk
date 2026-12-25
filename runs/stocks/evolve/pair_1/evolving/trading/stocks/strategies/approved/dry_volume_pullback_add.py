import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"].astype(float)
    ret = close.pct_change()

    # Risk estimates (past data only)
    vol_fast = ret.rolling(20, min_periods=20).std()
    vol_slow = ret.rolling(60, min_periods=40).std()

    # Pullback depth from the 20-day closing high, in units of the stock's own
    # typical two-week move
    high20 = close.rolling(20, min_periods=20).max()
    depth = -np.log(close / high20) / (vol_slow * np.sqrt(10))
    dip = ((depth - 0.3) / 0.9).clip(0.0, 1.0)

    # Selling pressure: average volume on recent down days against normal volume
    down_volume = volume.where(ret < 0).rolling(10, min_periods=3).mean()
    normal_volume = volume.rolling(60, min_periods=40).mean()
    pressure = down_volume / normal_volume.replace(0, np.nan)
    dry = ((1.15 - pressure) / 0.35).clip(0.0, 1.0)

    add = (dip * dry).fillna(0.0)
    # Keep an add for a few days so it does not flicker on and off
    add = add.rolling(7, min_periods=1).mean()

    # Size down volatile stocks
    size = (0.017 / vol_fast.replace(0, np.nan)).clip(upper=1.0)

    # Hold less while the whole market is below its long average
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    brake = pd.Series(np.where(mkt < mkt_avg, 0.55, 1.0), index=bars.index)
    brake = brake.rolling(5, min_periods=1).mean()

    position = (0.45 + 0.55 * add) * size * brake

    # Coarse steps to avoid paying costs on tiny resizes
    position = (position * 10).round() / 10
    return position.fillna(0.0).clip(0.0, 1.0)
