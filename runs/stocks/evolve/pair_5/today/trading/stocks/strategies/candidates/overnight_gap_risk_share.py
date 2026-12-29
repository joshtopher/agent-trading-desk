import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].where(bars["close"] > 0)
    open_ = bars["open"].where(bars["open"] > 0)

    # Split each day's move into the untradeable gap and the traded session.
    gap = np.log(open_ / close.shift(1))
    session = np.log(close / open_)

    gap_var = (gap ** 2).rolling(21, min_periods=15).sum()
    session_var = (session ** 2).rolling(21, min_periods=15).sum()
    share = gap_var / (gap_var + session_var).replace(0.0, np.nan)

    # How unusual is today's gap share against this stock's own past year.
    pct = share.rolling(252, min_periods=84).rank(pct=True)

    # Full position up to the 60th percentile, flat from the 95th.
    state = ((0.95 - pct) / 0.35).clip(0.0, 1.0)

    # Cap names whose overnight risk is large in absolute terms.
    gap_rms = np.sqrt((gap ** 2).rolling(63, min_periods=40).mean())
    cap = (0.012 / gap_rms.replace(0.0, np.nan)).clip(0.25, 1.0)

    # Smooth and use coarse steps so costs stay low.
    target = (state * cap).rolling(5, min_periods=1).mean()
    target = (target * 5).round() / 5

    return target.fillna(0.0).clip(0.0, 1.0)
