import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    ret = np.log(close / close.shift(1))

    # Volatility known before each day, used to define what counts as a shock.
    vol = ret.rolling(63, min_periods=42).std()
    prior_vol = vol.shift(1)

    # Outcome of the 5 days AFTER day t-5, fully known at day t.
    horizon = 5
    past_vol = vol.shift(horizon)
    after = ret.rolling(horizon).sum() / (past_vol * np.sqrt(horizon))

    # Was day t-5 a sharp down day?
    shock = (ret / prior_vol) < -1.5
    was_shock = shock.astype(float).shift(horizon).fillna(0.0)

    valid = after.notna()
    events = ((was_shock > 0) & valid).astype(float)

    window = 504
    count = events.rolling(window, min_periods=126).sum()
    total = (after.where(events > 0, 0.0)).rolling(window, min_periods=126).sum()
    after_shock = total / count.where(count > 0)
    usual = after.rolling(window, min_periods=126).mean()

    # Repair beyond the stock's ordinary drift, shrunk when there are few events.
    edge = (after_shock - usual) * (count / (count + 8.0))
    edge = edge.where(count >= 4).fillna(0.0)
    # Smooth so one new event does not flip the position.
    edge = edge.ewm(span=10, adjust=False).mean()

    base = 0.55 + 0.45 * (edge / 0.30).clip(-1.0, 1.0)

    # Keep account risk level: lighter in wild names and in weak markets.
    risk = (0.018 / vol).clip(0.4, 1.0).fillna(0.6)

    mkt = bars["mkt_close"].astype(float)
    mkt_avg = mkt.rolling(150, min_periods=60).mean()
    weak = (mkt < mkt_avg)
    market = pd.Series(np.where(weak, 0.7, 1.0), index=bars.index)

    target = (base * risk * market).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to limit costs.
    out = np.zeros(len(target))
    held = 0.0
    for i, value in enumerate(target.to_numpy()):
        if abs(value - held) >= 0.12:
            held = value
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
