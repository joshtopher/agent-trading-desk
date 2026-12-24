"""turn_of_month_trend: Month-end/start fund flows (pay-day, rebalancing) push equities up from roughly the 27th through the 3rd trading day of the next month.
Hold only that window and only above the 200d SMA: low exposure, calendar edge, small drawdowns."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    idx = pd.DatetimeIndex(bars.index)

    # Trading-day number within the month, counted from past rows only (1 = first session).
    month_key = pd.Series(idx.year * 100 + idx.month, index=bars.index)
    tdom = month_key.groupby(month_key).cumcount() + 1

    day = pd.Series(idx.day, index=bars.index)

    # Signal on day t is the position held from t to t+1.
    # day >= 27: hold into month end and across the boundary.
    # tdom <= 3: keep holding through the first few sessions of the new month.
    window = (day >= 27) | (tdom <= 3)

    # ponytail: single trend filter, no tuning grid; 200d is the standard regime line.
    sma200 = close.rolling(200, min_periods=200).mean()
    uptrend = close > sma200

    sig = (window & uptrend).astype(float)
    return sig.reindex(bars.index).fillna(0.0)


if __name__ == "__main__":
    dates = pd.bdate_range("2020-01-01", periods=400)
    px = pd.Series(np.linspace(100, 200, len(dates)), index=dates)
    df = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "volume": 1.0})
    s = generate_signals(df)
    assert s.index.equals(df.index)
    assert s.between(0, 1).all()
    assert s.iloc[:199].eq(0).all()  # no trend data yet
    # no lookahead: truncation must not change earlier signals
    s2 = generate_signals(df.iloc[:300])
    assert s2.equals(s.iloc[:300])
    assert s.iloc[200:].sum() > 0
    print("ok")
