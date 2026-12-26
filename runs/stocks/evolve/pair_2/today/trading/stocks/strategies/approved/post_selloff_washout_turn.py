import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped assumption: that one fixed stock trait earns a premium in every market.
    # Here the preferred trait changes with where the market is in its selloff cycle.
    close = bars["close"]
    mkt = bars["mkt_close"]

    ret = close.pct_change()
    vol = ret.ewm(span=40, min_periods=20).std() * np.sqrt(252)
    vol = vol.clip(lower=0.10)

    # Market state
    mkt_dd = mkt / mkt.rolling(252, min_periods=60).max() - 1.0
    worst_recent = mkt_dd.rolling(189, min_periods=40).min()
    ma50 = mkt.rolling(50, min_periods=30).mean()
    ma200 = mkt.rolling(200, min_periods=100).mean()

    # 0 when there was no real selloff lately, 1 after a deep one that has turned up
    depth = ((-worst_recent - 0.07) / 0.07).clip(0.0, 1.0).fillna(0.0)
    turned = (mkt > ma50).astype(float)
    phase = depth * turned

    # How washed out this stock is, measured against its own usual volatility
    stock_dd = close / close.rolling(252, min_periods=60).max() - 1.0
    washed = (-stock_dd / (1.2 * vol)).clip(0.0, 1.0).fillna(0.4)

    leader = (bars["xs_rank_126"].fillna(0.5) - 0.5)

    core = (0.15 / vol).clip(0.15, 0.75)
    tilt = 1.0 + phase * (1.6 * washed - 0.6) + (1.0 - phase) * 0.6 * leader

    # Step aside partly while a market decline is still running
    falling = (mkt < ma50) & (mkt < ma200)
    soft = (mkt < ma50) & ~falling
    exposure = pd.Series(1.0, index=bars.index)
    exposure[soft] = 0.8
    exposure[falling] = 0.45

    target = (core * tilt * exposure).clip(0.0, 1.0)
    target = target.ewm(span=5, min_periods=1).mean()

    # Coarse steps keep turnover, and so costs, low
    position = (target * 10.0).round() / 10.0
    position[vol.isna()] = 0.0
    return position.fillna(0.0).clip(0.0, 1.0)
