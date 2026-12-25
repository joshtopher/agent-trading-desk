import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Capital-gains overhang: price versus the volume-implied cost basis of holders.

    Assumption dropped from recent rejects: that a timed entry (dip, calendar window)
    pays after costs. This holds continuously and only changes size slowly.
    Every input at day t uses data up to and including day t.
    """
    close = bars["close"].astype(float)
    typical = (bars["high"] + bars["low"] + bars["close"]).astype(float) / 3.0
    volume = bars["volume"].astype(float).fillna(0.0)

    # Share of holdings assumed to change hands each day. A normal year of volume
    # replaces about 1.5 times the holder base (recency-weighted).
    usual = volume.rolling(252, min_periods=60).mean()
    share = (1.5 * volume / (252.0 * usual.replace(0.0, np.nan))).clip(0.0, 0.2)

    # Cost basis: heavy-volume days move it more. Built forward, one day at a time.
    prices = typical.to_numpy()
    shares = share.fillna(1.0 / 168.0).to_numpy()
    basis = np.empty(len(prices))
    last = np.nan
    for i in range(len(prices)):
        if np.isnan(last):
            last = prices[i]
        elif not np.isnan(prices[i]):
            last = shares[i] * prices[i] + (1.0 - shares[i]) * last
        basis[i] = last
    basis = pd.Series(basis, index=bars.index)

    # Gap to the cost basis, measured in the stock's own half-year volatility.
    daily_vol = close.pct_change().rolling(126, min_periods=60).std()
    gap = np.log(close / basis) / (daily_vol * np.sqrt(126.0))
    gap = gap.replace([np.inf, -np.inf], np.nan).rolling(5, min_periods=1).mean()

    # Half weight at break-even; full when holders are well in profit, flat when
    # they are deep under water.
    tilt = (0.5 + 0.8 * gap).clip(0.0, 1.0)

    # Smaller positions in volatile names.
    ann_vol = daily_vol * np.sqrt(252.0)
    size = (0.28 / ann_vol).clip(0.3, 1.0)

    # Market risk control, phased in over two weeks to avoid flip-flopping.
    mkt = bars["mkt_close"].astype(float)
    healthy = (mkt >= mkt.rolling(200, min_periods=100).mean()).astype(float)
    brake = 0.45 + 0.55 * healthy.rolling(10, min_periods=1).mean()

    target = (tilt * size * brake).fillna(0.0)

    # Only trade when the target has moved by a meaningful amount.
    values = target.to_numpy()
    held = np.zeros(len(values))
    current = 0.0
    for i, want in enumerate(values):
        if abs(want - current) >= 0.1 or (want == 0.0 and current != 0.0):
            current = want
        held[i] = current

    return pd.Series(held, index=bars.index).clip(0.0, 1.0)
