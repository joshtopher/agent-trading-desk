import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: exposure to rising market volatility is a priced risk.
    # No entry timing: the position is always on, only its size changes.
    close = bars["close"]
    mkt = bars["mkt_close"]

    ret = close.pct_change()
    mret = mkt.pct_change()

    # Weekly-horizon moves, so the measure reflects lasting shifts in the
    # market's volatility more than single large days.
    stock_week = close.pct_change(5)
    mkt_week = mkt.pct_change(5)
    mkt_vol = mret.rolling(21, min_periods=21).std()
    vol_shock = mkt_vol.diff(5)

    window = 252
    min_obs = 126
    c_sm = stock_week.rolling(window, min_periods=min_obs).corr(mkt_week)
    c_sv = stock_week.rolling(window, min_periods=min_obs).corr(vol_shock)
    c_mv = mkt_week.rolling(window, min_periods=min_obs).corr(vol_shock)

    # Partial correlation of the stock with volatility shocks, market held fixed.
    free_s = 1.0 - c_sm ** 2
    free_v = 1.0 - c_mv ** 2
    denom = np.sqrt(free_s.where(free_s > 0.001) * free_v.where(free_v > 0.001))
    partial = (c_sv - c_sm * c_mv) / denom
    partial = partial.replace([np.inf, -np.inf], np.nan).clip(-1.0, 1.0)

    # Negative exposure (falls as volatility rises) earns a larger position.
    # Unknown values, including the market itself, stay neutral.
    tilt = (0.5 - 2.5 * partial).clip(0.0, 1.0).fillna(0.5)
    tilt = tilt.rolling(21, min_periods=1).mean()

    # Size by the stock's own risk, measured slowly to limit turnover.
    vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252)
    size = (0.12 / vol.where(vol > 0.0)).clip(upper=1.0)

    target = size * (0.35 + 1.3 * tilt)
    target = target.ewm(span=5, adjust=False).mean()

    # Coarse steps avoid paying costs for tiny adjustments.
    target = (target * 20.0).round() / 20.0

    return target.fillna(0.0).clip(0.0, 1.0)
