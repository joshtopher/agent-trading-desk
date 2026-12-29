import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: WHO was trading when a stock gained matters. No market on/off
    # switch and no price trigger: every stock is sized continuously.
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()
    excess = ret - mkt

    # A day is "quiet" when volume is below the stock's own recent median.
    typical = bars["volume"].rolling(63, min_periods=40).median()
    quiet = (bars["volume"] < typical).astype(float)

    # Market-beating return earned on quiet days, as a t-statistic-like score.
    q_ret = (excess * quiet).fillna(0.0)
    total = q_ret.rolling(126, min_periods=100).sum()
    noise = np.sqrt((q_ret ** 2).rolling(126, min_periods=100).sum())
    score = (total / noise.replace(0.0, np.nan)).where(noise != 0.0, 0.0)

    # Base holding, tilted up or down by the quiet-day drift.
    tilt = 0.55 + 0.45 * np.tanh(score)

    # Gentle risk trim for unusually volatile names.
    vol = ret.rolling(63, min_periods=40).std() * np.sqrt(252)
    trim = (0.30 / vol.replace(0.0, np.nan)).clip(lower=0.4, upper=1.0)

    target = (tilt * trim).rolling(5, min_periods=1).mean()
    # Coarse steps keep turnover and costs low.
    target = (target * 5.0).round() / 5.0
    return target.fillna(0.0).clip(0.0, 1.0)
