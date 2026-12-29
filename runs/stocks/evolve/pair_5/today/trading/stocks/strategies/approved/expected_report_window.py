import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    excess = ret - bars["mkt_close"].pct_change()
    volume = bars["volume"]

    # A likely company report: a move far from the market on unusually heavy volume.
    # Both yardsticks use only the days before the one being judged.
    usual_volume = volume.rolling(63, min_periods=40).median().shift(1)
    usual_move = excess.rolling(63, min_periods=40).std().shift(1)
    event = ((volume > 1.8 * usual_volume) & (excess.abs() > 2.0 * usual_move)).astype(float)

    # How many of the last four quarters had an event about this far back?
    # shift(s).rolling(11) looks at lags s to s+10, all in the past.
    hits = pd.Series(0.0, index=bars.index)
    for quarter in (1, 2, 3, 4):
        start = 63 * quarter - 6
        hits += event.shift(start).rolling(11, min_periods=1).max().fillna(0.0)

    # A repeating pattern (two or more quarters) means a report is probably due.
    due = hits >= 2

    # Size by the stock's own risk, in coarse steps to avoid needless trading.
    vol = ret.rolling(63, min_periods=40).std() * np.sqrt(252)
    size = (0.30 / vol).clip(upper=1.0)
    size = (size * 5).round() / 5

    weight = pd.Series(np.where(due, 1.0, 0.25), index=bars.index)
    position = weight * size
    return position.fillna(0.0).clip(0.0, 1.0)
