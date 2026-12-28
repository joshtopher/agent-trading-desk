import numpy as np
import pandas as pd

# The five tunable numbers.
WINDOW = 50          # days for both volume rank and stock volatility
SHOCK_RANK = 0.9     # top tenth of the stock's own recent volume
HOLD_DAYS = 20       # how long a shock stays active
DAILY_RISK = 0.02    # daily volatility above which positions shrink
MARKET_WINDOW = 150  # market trend average


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"]

    vol_rank = volume.rolling(WINDOW, min_periods=WINDOW).rank(pct=True)

    # Quarterly expiry and index rebalance Fridays trade heavily for
    # mechanical reasons, so they carry no information about new attention.
    dates = pd.DatetimeIndex(bars.index)
    expiry = pd.Series(
        (dates.dayofweek == 4)
        & (dates.day >= 15)
        & (dates.day <= 21)
        & dates.month.isin([3, 6, 9, 12]),
        index=bars.index,
    )

    shock = (vol_rank >= SHOCK_RANK) & ~expiry
    recent_shock = shock.astype(float).rolling(HOLD_DAYS, min_periods=1).max()

    mkt = bars["mkt_close"]
    average = mkt.rolling(MARKET_WINDOW, min_periods=MARKET_WINDOW).mean()
    rising = (mkt >= average).astype(float)

    # Two equal votes: fully long with both, half with one, flat with none.
    target = (recent_shock + rising) / 2

    stock_vol = close.pct_change().rolling(WINDOW, min_periods=WINDOW).std()
    size = (DAILY_RISK / stock_vol).clip(upper=1.0)

    # Fifths, so that small volatility drifts do not cause trades.
    position = (target * size * 5).round() / 5
    return position.fillna(0.0).clip(0.0, 1.0)
