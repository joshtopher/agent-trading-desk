import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    open_ = bars["open"]

    # Split each day's move into the gap and the trading session.
    # Clipping stops one huge report day from dominating a whole quarter.
    overnight = np.log(open_ / close.shift(1)).clip(-0.08, 0.08)
    intraday = np.log(close / open_).clip(-0.08, 0.08)

    gap_var = (overnight ** 2).rolling(63, min_periods=42).sum()
    day_var = (intraday ** 2).rolling(63, min_periods=42).sum()
    share = gap_var / (gap_var + day_var).replace(0, np.nan)

    # Compare with the stock's own usual mix, so its sector or type does not matter.
    usual = share.rolling(252, min_periods=126).median()
    shift = share - usual

    # Own more when less of the risk than usual is coming through gaps.
    tilt = (0.5 - 5.0 * shift).clip(0.0, 1.0)
    tilt = tilt.rolling(10, min_periods=1).mean().fillna(0.5)

    # Volatility sizing keeps each name to a similar risk budget.
    ret = close.pct_change()
    vol = ret.rolling(42, min_periods=21).std() * np.sqrt(252)
    size = (0.25 / vol).clip(0.2, 1.0)

    # Scale down, but stay in, when the market is below its long average.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(mkt < mkt_avg, 0.5, 1.0), index=bars.index)

    target = (0.15 + 0.8 * tilt) * size * regime

    # Coarse steps to avoid paying costs on tiny changes.
    target = (target * 10).round() / 10
    return target.fillna(0.0).clip(0.0, 1.0)
