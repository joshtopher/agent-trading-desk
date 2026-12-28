import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # The five tunable numbers.
    window = 50          # history for both volume rank and volatility
    shock_rank = 0.9     # volume this high within its own history is a shock
    hold_days = 20       # how long a shock keeps the position up
    base = 0.2           # position held without a recent shock
    daily_risk = 0.02    # stocks more volatile than this get smaller positions

    close = bars["close"]
    volume = bars["volume"]
    ret = close.pct_change()

    # Volume compared with this stock's own recent days only.
    vol_rank = volume.rolling(window).rank(pct=True)

    # Quarterly expiry and index rebalance Fridays (third Friday of the
    # quarter's last month) trade heavily for mechanical reasons.
    dates = pd.DatetimeIndex(bars.index)
    expiry = pd.Series(
        (dates.dayofweek == 4)
        & (dates.day >= 15)
        & (dates.day <= 21)
        & dates.month.isin([3, 6, 9, 12]),
        index=bars.index,
    )

    shock = (vol_rank >= shock_rank) & ~expiry
    recent_shock = shock.astype(float).rolling(hold_days, min_periods=1).max()
    target = base + (1.0 - base) * recent_shock

    # Risk control: the stock's own volatility only. Rounded to coarse steps
    # so that small volatility drifts do not cause trades.
    stock_vol = ret.rolling(window).std()
    size = (daily_risk / stock_vol).clip(upper=1.0).round(1)

    position = (target * size).round(1)
    return position.fillna(0.0).clip(0.0, 1.0)
