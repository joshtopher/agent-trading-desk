import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: stay broadly invested and let the quality of each stock's own
    # past-year path set the size. No entry windows or short-lived triggers.
    close = bars["close"]
    ret = close.pct_change()

    # Past year of returns, skipping the latest month (short-term reversal).
    past = ret.shift(21)
    total = np.log1p(past).rolling(231, min_periods=105).sum()

    # Share of up days minus share of down days: high means the move arrived
    # in many small steps rather than a few jumps.
    sign = np.sign(past)
    breadth = sign.rolling(231, min_periods=105).mean()

    # 0 for a flat or negative balance of days, 1 for a very steady climb.
    steady = (breadth / 0.10).clip(0.0, 1.0)

    score = pd.Series(0.15, index=bars.index)
    rising = total > 0
    score[rising] = 0.45 + 0.55 * steady[rising]
    # Not enough history yet: hold a modest neutral position.
    score[total.isna()] = 0.40

    # Volatility-scaled size so that no single name dominates the risk.
    vol = ret.rolling(42, min_periods=15).std() * np.sqrt(252)
    size = (0.22 / vol).clip(0.0, 1.0)

    # Mild market-wide brake when SPY is turbulent against its own past year.
    mret = bars["mkt_close"].pct_change()
    mvol = mret.rolling(21, min_periods=15).std()
    base = mvol.rolling(252, min_periods=63).median()
    brake = (base / mvol).clip(0.5, 1.0).fillna(1.0)

    target = (score * size * brake).fillna(0.0)

    # Smooth and move in coarse steps to keep costs low.
    smooth = target.ewm(span=5, adjust=False).mean()
    position = (smooth * 10).round() / 10

    return position.clip(0.0, 1.0)
