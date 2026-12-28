import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: underreaction to news (continuation), not reversal of price dips.
    close = bars["close"]
    volume = bars["volume"]
    mkt = bars["mkt_close"]

    # Market-adjusted daily return
    excess = close.pct_change() - mkt.pct_change()

    # Trailing norms exclude the current day so a shock cannot hide itself
    usual_move = excess.rolling(60, min_periods=40).std().shift(1)
    usual_volume = volume.rolling(60, min_periods=40).median().shift(1)

    shock = (excess.abs() > 2.0 * usual_move) & (volume > 1.8 * usual_volume)

    # Remember the latest shock for about one quarter
    side = np.sign(excess).where(shock).ffill(limit=62)
    pre_price = close.shift(1).where(shock).ffill(limit=62)

    # The news stands only while price stays on the same side of the pre-news close
    good = (side > 0) & (close > pre_price)
    bad = (side < 0) & (close < pre_price)

    stock = pd.Series(0.65, index=bars.index)
    stock[good] = 1.0
    stock[bad] = 0.25

    # Simple market stress throttle
    trend_bad = mkt < mkt.rolling(200, min_periods=100).mean()
    mkt_vol = mkt.pct_change().rolling(20, min_periods=15).std() * np.sqrt(252)
    vol_high = mkt_vol > 0.22

    scale = pd.Series(1.0, index=bars.index)
    scale[trend_bad | vol_high] = 0.65
    scale[trend_bad & vol_high] = 0.35

    return (stock * scale).clip(0.0, 1.0).fillna(0.0)
