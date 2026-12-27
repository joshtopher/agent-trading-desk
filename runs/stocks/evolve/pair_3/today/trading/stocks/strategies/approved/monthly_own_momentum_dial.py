import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Shared assumption of the rejected ideas, now dropped: that a selective,
    # short-lived entry signal earns enough while mostly in cash. Here every
    # name is held, and its own slow momentum only decides how much.
    close = bars["close"]
    daily = close.pct_change()

    # Annualized volatility of the stock, using past rows only.
    vol = daily.rolling(63, min_periods=20).std() * np.sqrt(252)

    # Momentum as a noise-adjusted score: return divided by the move
    # that volatility alone would explain over the same span.
    # 12-month return skips the latest month (short-term reversal).
    long_ret = close.shift(21) / close.shift(252) - 1.0
    mid_ret = close / close.shift(126) - 1.0
    long_t = long_ret / (vol * np.sqrt(231 / 252))
    mid_t = mid_ret / (vol * np.sqrt(126 / 252))

    # Unknown history counts as neutral (0).
    strength = (long_t.clip(-2, 2).fillna(0.0) + mid_t.clip(-2, 2).fillna(0.0)) / 2.0
    dial = (0.55 + 0.45 * strength).clip(0.2, 1.0)

    # Risk sizing: volatile names get smaller positions.
    size = (0.25 / vol).clip(upper=1.0).fillna(0.5)

    target = dial * size

    # Decide once a month, on the first trading day of the month
    # (known on that day), and hold in between.
    month = pd.Series(bars.index.year * 12 + bars.index.month, index=bars.index)
    new_month = month != month.shift(1)
    monthly = target.where(new_month).ffill()

    # Round to coarse steps so tiny changes do not cause trades.
    monthly = (monthly * 10).round() / 10

    # Market stress brake with hysteresis: protects against fast crashes
    # that a monthly momentum reading is too slow to see.
    mkt_vol = bars["mkt_close"].pct_change().rolling(21, min_periods=15).std() * np.sqrt(252)
    state = pd.Series(np.nan, index=bars.index)
    state[mkt_vol > 0.28] = 1.0
    state[mkt_vol < 0.20] = 0.0
    stressed = state.ffill().fillna(0.0)

    position = monthly * (1.0 - 0.5 * stressed)
    return position.fillna(0.0).clip(0.0, 1.0)
