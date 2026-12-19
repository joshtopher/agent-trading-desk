"""donchian_breakout_chandelier: Trend-following: when price closes above its prior 55-day high while above the 200d SMA, buy, because breakouts to new highs tend to keep running.
Exit on a 3x ATR chandelier stop or a close below the prior 20-day low. The stop cuts losers early and keeps drawdown low."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)

    # Channels from PRIOR bars only (shift(1)), compared to today's close.
    hi55 = high.rolling(55).max().shift(1)
    lo20 = low.rolling(20).min().shift(1)
    sma200 = close.rolling(200).mean()

    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    c = close.values
    entry_ok = ((close > hi55) & (close > sma200)).values
    lo20v = lo20.values
    atrv = atr.values

    pos = np.zeros(len(c))
    in_pos = False
    peak = np.nan
    # ponytail: stateful trailing stop needs a loop; O(n) over daily bars is fine.
    for i in range(len(c)):
        if np.isnan(atrv[i]) or np.isnan(lo20v[i]):
            continue
        if in_pos:
            peak = max(peak, c[i])
            if c[i] < peak - 3.0 * atrv[i] or c[i] < lo20v[i]:
                in_pos = False
        elif entry_ok[i]:
            in_pos = True
            peak = c[i]
        pos[i] = 1.0 if in_pos else 0.0

    return pd.Series(pos, index=bars.index)


if __name__ == "__main__":
    idx = pd.date_range("2020-01-01", periods=400, freq="B")
    px = np.concatenate([np.linspace(100, 150, 300), np.linspace(150, 110, 100)])
    df = pd.DataFrame({"open": px, "high": px * 1.01, "low": px * 0.99, "close": px, "volume": 1e6}, index=idx)
    s = generate_signals(df)
    assert s.between(0, 1).all() and len(s) == len(df)
    assert s.iloc[250] == 1.0 and s.iloc[-1] == 0.0
    # No lookahead: truncating future bars must not change past signals.
    assert (generate_signals(df.iloc[:320]).values == s.iloc[:320].values).all()
    print("ok")
