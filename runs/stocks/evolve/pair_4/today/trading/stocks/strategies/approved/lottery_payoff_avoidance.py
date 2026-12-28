import numpy as np
import pandas as pd


def _top_mean(x, k=3):
    return float(np.mean(np.sort(x)[-k:]))


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()
    mret = mkt.pct_change()

    # Size of the best three days in the past month, stock versus market.
    stock_max = ret.rolling(21, min_periods=15).apply(_top_mean, raw=True)
    mkt_max = mret.rolling(21, min_periods=15).apply(_top_mean, raw=True)
    ratio = stock_max / mkt_max.clip(lower=0.005)
    ratio = ratio.rolling(5, min_periods=1).mean()

    # Modest upside tails get full weight, lottery-like ones very little.
    weight = pd.Series(
        np.interp(ratio.fillna(2.5).values, [1.4, 2.2, 3.0, 4.0], [1.0, 0.8, 0.4, 0.1]),
        index=bars.index,
    )

    # Market-wide risk control to limit account drawdown.
    trend_ma = mkt.rolling(150, min_periods=40).mean()
    weak = (mkt < trend_ma * 0.99).astype(float)
    mkt_vol = mret.rolling(20, min_periods=10).std() * np.sqrt(252)
    stressed = (mkt_vol > 0.24).astype(float)
    market_scale = (1.0 - 0.4 * weak) * (1.0 - 0.4 * stressed)

    target = (weight * market_scale).clip(0.0, 1.0)

    # Only trade when the target has moved enough, to keep costs low.
    out = np.zeros(len(target))
    held = 0.0
    for i, t in enumerate(target.values):
        if np.isnan(t):
            t = 0.0
        if abs(t - held) >= 0.2 or (t >= 0.99 and held < 0.99):
            held = t
        out[i] = held

    return pd.Series(out, index=bars.index)
