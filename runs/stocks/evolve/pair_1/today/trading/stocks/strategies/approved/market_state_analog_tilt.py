import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: stay invested at all times; no dip or date-window entry timing.
    # The tilt comes from how this stock did, versus SPY, after past days
    # that shared today's market state.
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float)

    ret = close.pct_change()
    mret = mkt.pct_change()

    # Market state: 3-month direction (up/down) x turbulence (high/low).
    trend = mkt / mkt.shift(63) - 1.0
    mvol = mret.rolling(21, min_periods=15).std()
    mvol_mid = mvol.rolling(252, min_periods=63).median()
    known = trend.notna() & mvol.notna() & mvol_mid.notna()
    state = (2 * (trend > 0).astype(int) + (mvol > mvol_mid).astype(int)).where(known)

    # Outcome of the last 21 days relative to SPY, in units of its own risk.
    horizon = 21
    rel_daily = ret - mret
    rel_vol = rel_daily.rolling(126, min_periods=42).std()
    rel_move = (close / close.shift(horizon) - 1.0) - (mkt / mkt.shift(horizon) - 1.0)
    # Risk is measured before the outcome window starts.
    outcome = rel_move / (rel_vol.shift(horizon) * np.sqrt(horizon))
    outcome = outcome.clip(-3.0, 3.0)

    # The state that preceded each outcome (both are known on day t).
    prior_state = state.shift(horizon)

    score = pd.Series(0.0, index=bars.index)
    for k in range(4):
        hit = (prior_state == k) & outcome.notna()
        total = outcome.where(hit, 0.0).cumsum()
        count = hit.astype(float).cumsum()
        # Shrink toward zero until there is a fair amount of history.
        estimate = total / (count + 126.0)
        score = score.where(~(state == k), estimate)

    tilt = 0.6 + 0.4 * np.tanh(8.0 * score)

    # Volatility-scaled size keeps drawdowns contained.
    vol = ret.rolling(42, min_periods=20).std() * np.sqrt(252)
    size = (0.20 / vol).clip(upper=1.0)

    target = (tilt * size).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # Smooth and step the position to limit turnover costs.
    target = target.ewm(span=8, adjust=False).mean()
    target = (target * 20.0).round() / 20.0
    return target.clip(0.0, 1.0)
