"""Bad news quarantine.

Assumption dropped from the recent rejections: that it pays to wait in cash for a
favourable market state or a rare setup. Here every stock is held by default, and
only the specific names that have just suffered company-specific damage are cut.
"""
import numpy as np
import pandas as pd

QUARANTINE_DAYS = 42


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mkt_ret = bars["mkt_close"].pct_change()
    excess = ret - mkt_ret

    # Size of a normal market-relative day, measured strictly before today.
    normal_move = excess.rolling(120, min_periods=40).std().shift(1)
    normal_volume = bars["volume"].rolling(60, min_periods=20).median().shift(1)

    # A shock is a large fall against the market, confirmed by heavy trading.
    shock = (
        (normal_move > 0.001)
        & (excess < -2.25 * normal_move)
        & (bars["volume"] > 1.5 * normal_volume)
    )

    # Trading days since the latest shock.
    day = pd.Series(np.arange(len(bars), dtype=float), index=bars.index)
    age = day - day.where(shock).ffill()
    recovery = (age / QUARANTINE_DAYS).clip(0.0, 1.0).fillna(1.0)

    # Plain risk budget so that wild names and wild spells take less capital.
    vol = ret.ewm(halflife=20, min_periods=20).std()
    size = (0.012 / vol).clip(upper=0.85)

    target = size * (0.15 + 0.85 * recovery)

    # Coarse steps avoid paying costs for tiny daily adjustments.
    target = (target * 10).round() / 10
    return target.fillna(0.0).clip(0.0, 1.0)
