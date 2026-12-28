import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float).ffill()

    # Log price relative to the market.
    rel = np.log(close) - np.log(mkt)
    step = rel.diff()

    # Old relative return: from up to 4 years ago to 1 year ago.
    # With shorter history, start from the first bar (needs 6 months of old data).
    end = rel.shift(252)
    start = rel.shift(1008)
    if len(rel) > 0:
        start = start.fillna(rel.iloc[0])
    old_ret = end - start

    count = pd.Series(np.arange(len(bars)), index=bars.index)
    span = (count.clip(upper=1008) - 252).where(count >= 378)

    # Scale by the stock's own relative volatility so calm and wild names compare.
    rel_vol = step.rolling(756, min_periods=252).std()
    z = old_ret / (rel_vol * np.sqrt(span))

    # Laggards get more, leaders less; neutral when unknown (and for SPY).
    tilt = 0.7 - 0.3 * np.tanh(1.5 * z)
    tilt = tilt.fillna(0.7)

    # Market risk throttle.
    mret = mkt.pct_change()
    mvol = mret.rolling(20, min_periods=10).std() * np.sqrt(252)
    mscale = (0.15 / mvol).clip(lower=0.35, upper=1.0).fillna(0.7)
    trend = mkt.rolling(200, min_periods=100).mean()
    mscale = mscale.where(~(mkt < trend), mscale * 0.75)

    # Mild cut for very volatile names (old laggards are often risky).
    svol = close.pct_change().rolling(60, min_periods=20).std() * np.sqrt(252)
    sscale = np.sqrt(0.30 / svol).clip(lower=0.6, upper=1.0).fillna(0.8)

    target = (tilt * mscale * sscale).clip(0.0, 1.0).fillna(0.0)

    # Only move when the target has changed materially, to limit costs.
    out = np.zeros(len(target))
    held = 0.0
    for i, value in enumerate(target.to_numpy()):
        if abs(value - held) >= 0.12:
            held = round(float(value), 1)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
