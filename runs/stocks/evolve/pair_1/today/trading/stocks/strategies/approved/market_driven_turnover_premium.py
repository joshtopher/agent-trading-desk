import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Liquidity-commonality tilt.

    The last rejected ideas mostly waited in cash for a short entry window, or
    held risky names without enough size control. This one stays invested all
    the time, sizes by volatility, and tilts only on a slow ownership trait.
    """
    close = bars["close"]
    ret = close.pct_change()
    mkt_move = bars["mkt_close"].pct_change().abs()

    # Unusual volume: today's log volume against its own recent typical level.
    log_vol = np.log(bars["volume"].where(bars["volume"] > 0))
    abnormal = log_vol - log_vol.rolling(63, min_periods=21).median()
    abnormal = abnormal.clip(-2.0, 2.0)

    # Cap extreme market days so a single crash does not set the estimate.
    cap = mkt_move.rolling(252, min_periods=63).quantile(0.98)
    move = mkt_move.where(mkt_move <= cap, cap)

    # How closely this stock's trading follows the size of market moves.
    link = abnormal.rolling(252, min_periods=126).corr(move)
    link = link.replace([np.inf, -np.inf], np.nan)
    score = (link / 0.40).clip(0.0, 1.0).fillna(0.5)
    score = score.ewm(span=21, adjust=False).mean()

    # Volatility sizing: the slower and faster estimates, whichever is higher.
    fast = ret.ewm(span=20, min_periods=20, adjust=False).std()
    slow = ret.rolling(126, min_periods=40).std()
    risk = pd.concat([fast, slow], axis=1).max(axis=1)
    size = (0.012 / risk.replace(0.0, np.nan)).clip(upper=1.0)

    target = size * (0.20 + 0.80 * score)

    # Coarse steps keep turnover and costs low.
    target = target.ewm(span=5, adjust=False).mean()
    target = (target * 10.0).round() / 10.0
    return target.fillna(0.0).clip(0.0, 1.0)
