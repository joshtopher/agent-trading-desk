import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    market = bars["mkt_close"].astype(float)

    ret = close.pct_change()
    mret = market.pct_change()

    # Market volatility and the direction it is moving.
    mvol = mret.rolling(21, min_periods=15).std()
    log_mvol = np.log(mvol.where(mvol > 0))

    # How this stock's weekly return has moved with weekly changes in market volatility.
    shock = log_mvol.diff(5)
    weekly = close.pct_change(5)
    link = weekly.rolling(252, min_periods=126).corr(shock)
    link = link.replace([np.inf, -np.inf], np.nan).fillna(-0.3).clip(-0.7, 0.3)

    # +1 means market risk is building fast, -1 means it is fading fast.
    direction = np.tanh((log_mvol - log_mvol.shift(10)) / 0.25).fillna(0.0)

    # Exposed names (negative link) shrink when risk builds and grow when it fades.
    dial = (0.65 + 1.1 * link * direction).clip(0.15, 1.0)

    # Trim wild names so no single stock dominates account risk.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.28 / vol).clip(upper=1.0).fillna(0.5)

    target = (dial * size).rolling(5, min_periods=1).mean().clip(0.0, 1.0)

    # No-trade band to limit costs.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if np.isfinite(want) and abs(want - held) >= 0.12:
            held = float(want)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
