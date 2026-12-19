"""ibs_reversal_uptrend: Large caps in long-term uptrends (close > 200d SMA) that close near the day's low (IBS < 0.15) tend to bounce the next few days.
Buy the weak close, exit on a strong close (IBS > 0.75), a close above the prior high, or a 5-day time stop; brief holds keep exposure and drawdown low."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    close = bars["close"].astype(float)

    rng = high - low
    # ponytail: zero-range bar -> neutral IBS 0.5
    ibs = ((close - low) / rng.where(rng > 0)).fillna(0.5)
    sma200 = close.rolling(200, min_periods=200).mean()
    prev_high = high.shift(1)

    entry = (ibs < 0.15) & (close > sma200)

    c = close.to_numpy()
    ib = ibs.to_numpy()
    ph = prev_high.to_numpy()
    en = entry.to_numpy()
    pos = np.zeros(len(c))

    in_pos = False
    held = 0
    for t in range(len(c)):
        if in_pos:
            held += 1
            exit_now = ib[t] > 0.75 or (not np.isnan(ph[t]) and c[t] > ph[t]) or held >= 5
            if exit_now:
                in_pos = False
                held = 0
        if not in_pos and en[t]:
            in_pos = True
            held = 0
        pos[t] = 1.0 if in_pos else 0.0

    return pd.Series(pos, index=bars.index)


if __name__ == "__main__":
    idx = pd.date_range("2020-01-01", periods=400, freq="B")
    rs = np.random.default_rng(0)
    cl = 100 * np.exp(np.cumsum(rs.normal(0.0005, 0.01, 400)))
    df = pd.DataFrame({"open": cl, "high": cl * 1.01, "low": cl * 0.99, "close": cl, "volume": 1e6}, index=idx)
    s = generate_signals(df)
    assert s.index.equals(df.index) and s.between(0, 1).all()
    assert (s.iloc[:200] == 0).all()
    # lookahead check: truncating future bars must not change past signals
    assert (generate_signals(df.iloc[:300]) == s.iloc[:300]).all()
    print("ok")
