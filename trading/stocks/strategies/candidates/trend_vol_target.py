"""trend_vol_target: Long only when price sits above its 200-day SMA, so it is out of the market during sustained downtrends.
Position size is 12% annual vol divided by 20-day realized vol, capped at 1 and stepped in quarters, to limit drawdowns and trading costs."""

import numpy as np
import pandas as pd

TARGET_VOL = 0.12   # annualized
TREND_LEN = 200
VOL_LEN = 20


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    ret = close.pct_change()

    # trend filter: uses bars up to and including day t only
    sma = close.rolling(TREND_LEN, min_periods=TREND_LEN).mean()
    in_trend = (close > sma).astype(float)

    # inverse-vol sizing
    vol = ret.rolling(VOL_LEN, min_periods=VOL_LEN).std() * np.sqrt(252)
    size = (TARGET_VOL / vol).clip(upper=1.0)

    # ponytail: quarter steps cut churn from daily vol noise; finer steps if fees prove negligible
    size = np.floor(size * 4) / 4

    signal = (in_trend * size).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return signal.clip(0.0, 1.0)


if __name__ == "__main__":
    idx = pd.date_range("2020-01-01", periods=400, freq="B")
    px = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0.0005, 0.01, 400))), index=idx)
    df = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "volume": 1.0})
    s = generate_signals(df)
    assert s.index.equals(df.index) and s.between(0, 1).all()
    assert (s.iloc[:TREND_LEN - 1] == 0).all()
    # lookahead check: truncating future bars must not change past signals
    assert s.iloc[:300].equals(generate_signals(df.iloc[:300]))
    print("ok")
