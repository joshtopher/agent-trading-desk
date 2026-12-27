import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Tilt a volatility-sized core by the stock's same-season record.

    For each of up to five past years, measure how the stock did against SPY
    over the 21 trading days that followed this point of the year. Every
    window used ended at least 231 bars ago, so only past data is read.
    """
    close = bars["close"]
    market = bars["mkt_close"]
    horizon = 21
    year = 252

    past = {}
    for k in range(1, 6):
        start = year * k
        end = start - horizon
        stock_ret = close.shift(end) / close.shift(start) - 1.0
        market_ret = market.shift(end) / market.shift(start) - 1.0
        past[k] = stock_ret - market_ret
    seasons = pd.DataFrame(past, index=bars.index)

    count = seasons.count(axis=1)
    average = seasons.mean(axis=1)

    returns = close.pct_change()
    vol = returns.rolling(63, min_periods=20).std()

    # Seasonal edge in units of a typical one-month move, trusted more
    # when more years of history support it.
    scale = (vol * np.sqrt(horizon)).replace(0.0, np.nan)
    trust = count / (count + 2.0)
    score = (average / scale * trust).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    tilt = np.tanh(3.0 * score)

    core = 0.6 + 0.4 * tilt

    annual_vol = vol * np.sqrt(year)
    risk = (0.28 / annual_vol).clip(lower=0.35, upper=1.0).fillna(0.5)

    slow = market.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(market < slow, 0.75, 1.0), index=bars.index)

    target = (core * risk * regime).rolling(5, min_periods=1).mean()
    # Coarse steps keep turnover and costs low.
    target = (target * 10.0).round() / 10.0
    return target.clip(0.0, 1.0).fillna(0.0)
