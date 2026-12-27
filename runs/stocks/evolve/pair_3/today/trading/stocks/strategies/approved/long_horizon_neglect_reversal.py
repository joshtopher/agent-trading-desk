import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    market = bars["mkt_close"].astype(float).ffill()

    # Stock price relative to the market, in logs
    rel = np.log(close / market).replace([np.inf, -np.inf], np.nan).ffill()

    # Relative performance from about three years ago to one year ago.
    # With less than three years of history, start from the first bar.
    end = rel.shift(252)
    start = rel.shift(756)
    if len(rel) > 0:
        start = start.fillna(rel.iloc[0])
    count = pd.Series(np.arange(len(rel)), index=rel.index, dtype=float)
    span = (count - 252).clip(lower=0, upper=504)

    rel_vol = rel.diff().rolling(504, min_periods=126).std()
    z = (end - start) / (rel_vol * np.sqrt(span.where(span >= 126)))
    z = z.replace([np.inf, -np.inf], np.nan).clip(-3, 3).fillna(0.0)

    # Lean toward long-neglected names, away from long-celebrated ones
    tilt = 0.6 - 0.35 * np.tanh(z)

    # Lighter in wild names
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    risk = (0.28 / vol).clip(lower=0.35, upper=1.0).fillna(0.6)

    # Modest trim when the whole market is in a slow downtrend
    avg = market.rolling(200, min_periods=100).mean()
    trim = pd.Series(np.where(market < avg, 0.7, 1.0), index=close.index)

    target = (tilt * risk * trim).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to limit costs
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if abs(want - held) >= 0.12:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
