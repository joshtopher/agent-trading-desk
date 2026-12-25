import numpy as np
import pandas as pd


def _top_days(returns, window=63, count=5):
    """Average of the largest daily returns in the trailing window."""
    return returns.rolling(window, min_periods=window).apply(
        lambda x: np.sort(x)[-count:].mean(), raw=True
    )


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change().fillna(0.0)
    mkt = bars["mkt_close"].ffill()
    mkt_ret = mkt.pct_change().fillna(0.0)

    # How lottery-like the stock is, compared with the market over the same days.
    # Using a ratio keeps the measure comparable between calm and wild years.
    stock_max = _top_days(ret)
    mkt_max = _top_days(mkt_ret)
    ratio = stock_max / mkt_max.where(mkt_max > 0)
    # Smooth so one spike entering or leaving the window does not flip the position.
    ratio = ratio.rolling(10, min_periods=1).mean()

    # Full weight for market-like names, none for the most lottery-like ones.
    quality = ((3.0 - ratio) / 1.5).clip(0.0, 1.0)

    vol = ret.rolling(63, min_periods=63).std() * np.sqrt(252)
    size = (0.18 / vol.where(vol > 0)).clip(upper=1.0)

    # Mild brake in a long market downtrend to contain drawdowns.
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    brake = pd.Series(np.where(mkt < mkt_avg, 0.5, 1.0), index=bars.index)

    raw = (quality * size * brake).fillna(0.0).clip(0.0, 1.0)

    # Only trade when the target moves enough to be worth the cost.
    out = np.zeros(len(raw))
    held = 0.0
    for i, target in enumerate(raw.to_numpy()):
        if target < 0.05:
            held = 0.0
        elif abs(target - held) >= 0.15:
            held = float(target)
        out[i] = held

    return pd.Series(out, index=bars.index)
