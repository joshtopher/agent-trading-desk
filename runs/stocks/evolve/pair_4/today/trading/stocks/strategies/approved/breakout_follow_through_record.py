import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float).ffill()

    ret = close.pct_change()
    mret = mkt.pct_change()

    look = 20
    horizon = 10

    # A break is a close outside the range of the PRIOR 20 closes.
    top = close.shift(1).rolling(look, min_periods=look).max()
    bottom = close.shift(1).rolling(look, min_periods=look).min()
    direction = pd.Series(0.0, index=bars.index)
    direction[close > top] = 1.0
    direction[close < bottom] = -1.0

    # Outcome of the break made `horizon` days ago, known only today:
    # market-relative move since then, signed by the break's direction,
    # in units of the stock's own risk at the time of the break.
    vol = ret.rolling(63, min_periods=40).std()
    excess = (close / close.shift(horizon) - 1.0) - (mkt / mkt.shift(horizon) - 1.0)
    past_dir = direction.shift(horizon)
    scale = (vol.shift(horizon) * math.sqrt(horizon)).replace(0.0, np.nan)
    outcome = (past_dir * excess / scale).clip(-3.0, 3.0)
    outcome = outcome.where(past_dir != 0.0)

    valid = outcome.notna().astype(float)
    n = valid.rolling(504, min_periods=126).sum()
    total = outcome.fillna(0.0).rolling(504, min_periods=126).sum()
    # Shrunk t-like score: few events means little conviction.
    record = (total / np.sqrt(n + 20.0)).where(n >= 8)
    record = record.fillna(0.0)

    # Direction of the latest break (carried forward until the opposite one).
    state = direction.replace(0.0, np.nan).ffill().fillna(0.0)

    lean = (record * state / 1.0).clip(-1.0, 1.0)
    base = 0.7 + 0.3 * lean

    # Portfolio-level risk control from the market only.
    mvol = mret.rolling(20, min_periods=15).std()
    normal = mvol.rolling(252, min_periods=60).median()
    calm = (normal / mvol).clip(0.4, 1.0).fillna(1.0)
    slow = mkt.rolling(200, min_periods=100).mean()
    weak = pd.Series(1.0, index=bars.index)
    weak[mkt < slow] = 0.7

    target = (base * calm * weak).clip(0.0, 1.0).fillna(0.0)

    # Wide step band to keep turnover and costs low.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i in range(len(values)):
        if abs(values[i] - held) >= 0.15:
            held = round(float(values[i]) * 10.0) / 10.0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
