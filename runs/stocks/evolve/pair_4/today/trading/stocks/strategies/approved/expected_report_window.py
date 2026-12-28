import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mkt_ret = bars["mkt_close"].pct_change()

    # Size of each day's firm-specific shock: unusual volume times unusual
    # market-relative move, both judged against the preceding quarter only.
    excess = ret - mkt_ret
    usual_move = excess.rolling(63, min_periods=40).std().shift(1)
    usual_volume = bars["volume"].rolling(63, min_periods=40).median().shift(1)
    move = excess.abs() / usual_move.replace(0, np.nan)
    turnover = bars["volume"] / usual_volume.replace(0, np.nan)
    event = ((turnover > 1.8) & (move > 2.0) & (turnover * move > 5.0)).astype(float)

    # Did a shock occur about 1 to 4 quarters before the coming two weeks?
    # At day t, each term covers past days t-63q-1 through t-63q+10.
    near = event.rolling(12, min_periods=1).max()
    hits = sum(near.shift(63 * q - 10).fillna(0.0) for q in range(1, 5))

    # Require the cycle to have repeated; three or more hits is strongest.
    exposure = pd.Series(0.55, index=bars.index)
    exposure[hits >= 2] = 0.8
    exposure[hits >= 3] = 1.0

    # Mild cut in turbulent markets, relative to the past year's norm.
    mkt_vol = mkt_ret.rolling(20).std()
    normal_vol = mkt_vol.rolling(252, min_periods=126).median()
    turbulent = mkt_vol > 1.4 * normal_vol
    exposure = exposure.where(~turbulent, exposure * 0.6)

    return exposure.clip(0.0, 1.0).fillna(0.0)
