import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Price impact: absolute return per dollar traded (Amihud illiquidity).
    dollar_volume = (close * bars["volume"]).replace(0, np.nan)
    impact = ret.abs() / dollar_volume

    # Compare the last month with the stock's own past year.
    # Medians keep a single news day from dominating.
    recent = impact.rolling(21, min_periods=15).median()
    usual = impact.rolling(252, min_periods=126).median()
    change = np.log(recent.replace(0, np.nan) / usual.replace(0, np.nan))

    # 1 = much more liquid than usual, 0 = much less, 0.5 = normal or unknown.
    score = (0.5 - change / 0.7).clip(0.0, 1.0).fillna(0.5)

    # Smaller positions in more volatile stocks.
    vol = ret.rolling(63, min_periods=21).std()
    size = (0.013 / vol).clip(upper=1.0)

    # Market-wide liquidity tends to vanish in falling markets: hold less then.
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    brake = pd.Series(np.where(weak, 0.5, 1.0), index=bars.index)

    target = size * (0.1 + 0.85 * score) * brake

    # Smooth and use coarse steps to keep turnover and costs low.
    target = target.rolling(5, min_periods=1).mean()
    target = (target * 8).round() / 8

    return target.fillna(0.0).clip(0.0, 1.0)
