import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Risk-scaled core holding, tilted by House members' disclosed net buying.

    The shared premise of recent failures (be mostly flat and wait for a price
    or date window) is dropped: the position is always on, and only its size
    changes. Every input uses data up to and including day t.
    """
    idx = bars.index
    close = bars["close"].astype(float)

    def column(name):
        if name in bars.columns:
            return bars[name].astype(float).fillna(0.0).clip(lower=0.0)
        return pd.Series(0.0, index=idx)

    buys = column("sig_congress_buys_30d")
    sells = column("sig_congress_sells_30d")

    # Net direction of filings, shrunk toward zero when there are few of them.
    # The 30-day counts are averaged again so one filing fades in and out.
    buys_slow = buys.rolling(42, min_periods=1).mean()
    sells_slow = sells.rolling(42, min_periods=1).mean()
    direction = (buys_slow - sells_slow) / (buys_slow + sells_slow + 1.0)

    # Buying that is unusual for this stock (heavily traded names are always
    # filed about, so compare each stock with its own past year).
    net = buys - sells
    usual = net.rolling(252, min_periods=60).mean()
    spread = net.rolling(252, min_periods=60).std()
    surprise = ((net - usual) / (spread + 1.0)).clip(-2.0, 2.0) / 2.0
    surprise = surprise.rolling(10, min_periods=1).mean().fillna(0.0)

    tilt = (1.0 + 0.6 * direction + 0.4 * surprise).clip(0.3, 1.7)

    # Size each name by its own risk so volatile stocks do not dominate.
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252.0)
    core = (0.17 / vol).clip(0.15, 0.70)

    # Trim everything when the market itself is unusually turbulent.
    mkt_ret = bars["mkt_close"].astype(float).pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=15).std()
    mkt_usual = mkt_vol.rolling(252, min_periods=60).median()
    turbulence = (mkt_usual / mkt_vol).clip(0.5, 1.0).fillna(1.0)

    position = (core * tilt * turbulence).fillna(0.0).clip(0.0, 1.0)

    # Move in coarse steps to avoid paying costs on tiny adjustments.
    position = (position * 20.0).round() / 20.0

    return pd.Series(position.values, index=idx)
