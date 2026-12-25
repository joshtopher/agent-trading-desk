import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: no selective entry window. The position is always on, and what
    # changes is how this stock's own past return is read.
    close = bars["close"].astype(float)
    ret = np.log(close / close.shift(1))

    # Variance ratio: variance of 10-day returns against 10 x daily variance,
    # both over the trailing year. Above 1 means moves have tended to continue,
    # below 1 means they have tended to reverse.
    var_1 = ret.rolling(252, min_periods=126).var()
    ret_10 = ret.rolling(10).sum()
    var_10 = ret_10.rolling(252, min_periods=126).var()
    ratio = var_10 / (10.0 * var_1.replace(0.0, np.nan))
    persistence = np.tanh(3.0 * (ratio - 1.0)).fillna(0.0)

    # The stock's own 3-month move, in units of its own volatility.
    vol = ret.rolling(63, min_periods=20).std()
    move = ret.rolling(63).sum() / (vol.replace(0.0, np.nan) * np.sqrt(63.0))
    move = np.tanh(move).fillna(0.0)

    # Volatility-scaled size keeps each name's risk similar and limits drawdown.
    annual_vol = vol * np.sqrt(252.0)
    size = (0.20 / annual_vol.replace(0.0, np.nan)).clip(upper=1.0)

    # Positive persistence follows the move; negative persistence fades it.
    weight = 0.65 + 0.35 * persistence * move

    position = (size * weight).fillna(0.0)
    # Light smoothing and coarse steps avoid paying costs on tiny changes.
    position = position.ewm(span=5, adjust=False).mean()
    position = (position * 10.0).round() / 10.0
    return position.clip(0.0, 1.0)
