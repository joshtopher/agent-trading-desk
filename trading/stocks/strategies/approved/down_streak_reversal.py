"""down_streak_reversal: In long-term uptrends (close > 200d SMA), a run of 3+ straight lower closes that ends below the 20-day mean is short-term selling exhaustion that usually snaps back.
Buy at that close and exit on the first up close or after 5 days. Short holds and low exposure keep drawdown small."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    n = len(close)

    sma200 = close.rolling(200, min_periods=200).mean()
    sma20 = close.rolling(20, min_periods=20).mean()

    down = (close < close.shift(1)).astype(int)
    # length of current consecutive down-close streak, using bars up to t only
    streak = down.groupby((down == 0).cumsum()).cumsum()

    entry = (close > sma200) & (streak >= 3) & (close < sma20)
    up_close = close > close.shift(1)

    entry_v = entry.fillna(False).to_numpy()
    up_v = up_close.fillna(False).to_numpy()

    pos = np.zeros(n)
    holding = False
    days_held = 0
    max_hold = 5
    for i in range(n):
        if holding:
            days_held += 1
            if up_v[i] or days_held >= max_hold:
                holding = False
                days_held = 0
        if not holding and entry_v[i]:
            holding = True
            days_held = 0
        pos[i] = 1.0 if holding else 0.0

    return pd.Series(pos, index=bars.index)


if __name__ == "__main__":
    idx = pd.date_range("2020-01-01", periods=400, freq="B")
    rng = np.random.default_rng(0)
    px = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, len(idx))))
    df = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "volume": 1.0}, index=idx)
    s = generate_signals(df)
    assert s.index.equals(df.index) and s.between(0, 1).all()
    # no lookahead: truncating the future must not change past signals
    assert (generate_signals(df.iloc[:300]) == s.iloc[:300]).all()
