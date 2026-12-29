import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: where a stock closes inside its daily range shows short-term
    # selling pressure. It does not depend on the stock being in an uptrend.
    close = bars["close"]
    day_range = bars["high"] - bars["low"]
    location = (close - bars["low"]) / day_range.where(day_range > 0)
    location = location.clip(0.0, 1.0).fillna(0.5)

    # Average over a week so one noisy bar does not flip the position.
    weak = location.rolling(5, min_periods=5).mean()
    tilt = ((0.56 - weak) / 0.22).clip(0.0, 1.0).fillna(0.0)

    # Risk sizing: calmer stocks and calmer markets get more capital.
    stock_vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    stock_scale = (0.32 / stock_vol).clip(0.35, 1.0)

    mkt_vol = bars["mkt_close"].pct_change().rolling(20, min_periods=20).std() * np.sqrt(252)
    mkt_scale = (0.15 / mkt_vol).clip(0.3, 1.0)

    target = (0.42 + 0.53 * tilt) * stock_scale * mkt_scale
    target = target.fillna(0.0).clip(0.0, 1.0)

    # Trade only when the target has moved enough to be worth the cost.
    values = target.to_numpy()
    held = np.zeros(len(values))
    current = 0.0
    for i, want in enumerate(values):
        if abs(want - current) >= 0.12 or want == 0.0:
            current = want
        held[i] = current

    return pd.Series(held, index=bars.index)
