import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Amihud price impact: absolute return per dollar traded
    dollars = (close * bars["volume"]).replace(0, np.nan)
    impact = ret.abs() / dollars

    # Two-month average impact compared with its own past year
    recent = impact.rolling(42, min_periods=30).mean()
    level = np.log(recent.where(recent > 0))
    usual = level.rolling(252, min_periods=126).mean()
    spread = level.rolling(252, min_periods=126).std()
    z = (level - usual) / spread.replace(0, np.nan)

    # 1 when impact is well below normal, 0 when well above, 0.5 if unknown
    depth = (0.5 - 0.45 * z).clip(0.0, 1.0).fillna(0.5)

    # Risk cap so that very volatile names do not dominate the account
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    cap = (0.28 / vol.replace(0, np.nan)).clip(upper=1.0).fillna(0.5)

    target = (0.2 + 0.8 * depth) * cap

    # Smooth and use coarse steps to limit turnover and costs
    target = target.ewm(span=10, adjust=False).mean()
    target = (target * 8).round() / 8

    return target.clip(0.0, 1.0).fillna(0.0)
