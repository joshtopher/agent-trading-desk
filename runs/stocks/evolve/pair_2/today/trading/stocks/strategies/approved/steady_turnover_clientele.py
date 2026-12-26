import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: a price pattern or calendar window in a small, defensive
    # book pays enough. Here the premise is about who trades the stock, and the
    # book stays broadly invested.
    close = bars["close"]
    volume = bars["volume"].where(bars["volume"] > 0)

    # Day-to-day unevenness of volume, measured against its own recent typical
    # level so that slow growth or decline in trading does not count.
    typical = volume.rolling(63, min_periods=21).median()
    surprise = np.log(volume / typical)
    # Cap single extreme days so one report does not dominate half a year.
    surprise = surprise.clip(-1.5, 1.5)
    unevenness = surprise.rolling(126, min_periods=63).std()

    # An absolute scale, so steady stocks get more than erratic ones.
    steadiness = ((0.50 - unevenness) / 0.22).clip(0.0, 1.0)

    # Risk sizing: about equal risk per stock.
    daily_vol = close.pct_change().rolling(63, min_periods=21).std()
    size = (0.015 / daily_vol).clip(0.0, 1.0)

    # Trim when the market is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    market = pd.Series(np.where(mkt < mkt_avg, 0.5, 1.0), index=bars.index)

    target = size * (0.15 + 0.85 * steadiness) * market

    # Smooth and step the position to keep turnover and costs low.
    target = target.rolling(5, min_periods=1).mean()
    target = (target * 10).round() / 10

    return target.fillna(0.0).clip(0.0, 1.0)
