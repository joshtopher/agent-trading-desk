import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: that short-term falls rebound enough to pay costs while
    # mostly in cash. This stays broadly invested and never adds on weakness.
    close = bars["close"].astype(float)
    ret = close.pct_change()
    mkt_ret = bars["mkt_close"].astype(float).pct_change()

    tilt = pd.Series(0.0, index=bars.index)
    windows = (50, 100, 200)
    for n in windows:
        avg = close.rolling(n, min_periods=n).mean()
        state = (close > avg).astype(float).where(avg.notna())

        # Past record of this rule on this stock: correlation between
        # yesterday's state and today's return (ignores the stock's drift).
        # Only data up to day t is used.
        prior = state.shift(1)
        corr = prior.rolling(504, min_periods=189).corr(ret)
        corr = corr.replace([np.inf, -np.inf], np.nan)
        count = (prior * 0 + ret * 0 + 1).rolling(504, min_periods=1).sum()
        score = (corr * np.sqrt(count) / 1.25).clip(0.0, 1.0).fillna(0.0)

        # Where the rule has no proven record the tilt is zero.
        direction = (2.0 * state - 1.0).fillna(0.0)
        tilt = tilt + score * direction / len(windows)

    # Above trend in a trendable stock: up to full. Below: down toward 0.25.
    position = 0.78 + tilt.where(tilt < 0, 0.6 * tilt).where(tilt >= 0, 0.55 * tilt)

    # Risk control: scale down when the market or the stock is turbulent.
    mkt_vol = mkt_ret.ewm(span=20, min_periods=20).std() * np.sqrt(252)
    mkt_scale = (0.17 / mkt_vol).clip(0.4, 1.1).fillna(1.0)
    stock_vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252)
    stock_scale = (0.38 / stock_vol).clip(0.55, 1.1).fillna(1.0)

    target = (position * mkt_scale * stock_scale).clip(0.0, 1.0).fillna(0.0)

    # Wide band so small wobbles do not trade.
    out = np.zeros(len(target))
    held = 0.0
    for i, x in enumerate(target.to_numpy()):
        if abs(x - held) >= 0.15 or (x >= 0.99 and held < 0.99):
            held = float(round(x * 20) / 20)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
