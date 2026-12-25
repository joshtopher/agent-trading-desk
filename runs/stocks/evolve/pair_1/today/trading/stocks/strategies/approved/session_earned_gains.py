import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: WHERE in the day a stock earns its return (session vs opening gap)
    # says who is buying. No entry timing: exposure is held continuously.
    close = bars["close"]
    opn = bars["open"]

    overnight = np.log(opn / close.shift(1))
    intraday = np.log(close / opn)
    daily = np.log(close / close.shift(1))

    # Cap each leg using volatility known the day before, so that one earnings
    # gap cannot dominate half a year of behaviour.
    cap = 3.0 * daily.rolling(63, min_periods=42).std().shift(1)
    overnight = overnight.clip(lower=-cap, upper=cap)
    intraday = intraday.clip(lower=-cap, upper=cap)

    # t-statistic of the session-minus-gap return spread over about six months.
    spread = intraday - overnight
    mean = spread.rolling(126, min_periods=84).mean()
    std = spread.rolling(126, min_periods=84).std()
    count = spread.rolling(126, min_periods=84).count()
    tstat = mean / std.replace(0.0, np.nan) * np.sqrt(count)

    tilt = (0.6 + 0.35 * tstat).clip(0.0, 1.0)

    # Volatility-scaled size for the stock.
    stock_vol = daily.rolling(42, min_periods=30).std()
    stock_scale = (0.016 / stock_vol).clip(upper=1.0)

    # Shrink smoothly when the market is turbulent or below its long average.
    mkt = bars["mkt_close"]
    mkt_vol = mkt.pct_change().rolling(21, min_periods=15).std()
    mkt_scale = (0.010 / mkt_vol).clip(upper=1.0)
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    trend_scale = pd.Series(np.where(weak, 0.7, 1.0), index=bars.index)

    target = tilt * stock_scale * mkt_scale * trend_scale

    # Smooth and move in coarse steps to keep turnover and costs low.
    target = target.ewm(span=10, adjust=False, ignore_na=True).mean()
    target = (target * 5.0).round() / 5.0

    return target.where(tstat.notna(), 0.0).fillna(0.0).clip(0.0, 1.0)
