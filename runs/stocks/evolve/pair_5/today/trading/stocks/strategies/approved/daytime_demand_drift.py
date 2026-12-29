import numpy as np
import pandas as pd

# Premise: split each day's return into the overnight gap and the open-to-close
# session, and rank a stock only on the session part. This drops the assumption
# behind the recent rejections (that weakness or neglect gets rewarded).

LOOKBACK = 126       # about six months of sessions
MIN_HISTORY = 84
ENTER = 0.60         # t-statistic of session returns needed to buy
EXIT = -0.20         # wide gap between entry and exit limits turnover
TARGET_VOL = 0.22    # annualised volatility per position
STEP = 0.25          # position sizes move in coarse steps


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    open_ = bars["open"].astype(float)

    # Session (open to close) log return, known at that day's close.
    session = np.log(close / open_.where(open_ > 0))
    session = session.replace([np.inf, -np.inf], np.nan)
    # Limit the pull of any single day, so one wild session cannot decide.
    session = session.clip(-0.08, 0.08)

    roll = session.rolling(LOOKBACK, min_periods=MIN_HISTORY)
    tstat = roll.mean() / roll.std().replace(0.0, np.nan) * np.sqrt(roll.count())
    tstat = tstat.rolling(5, min_periods=1).mean()

    # Volatility sizing uses the whole return, overnight risk included.
    vol = close.pct_change().rolling(63, min_periods=40).std() * np.sqrt(252)
    size = (TARGET_VOL / vol.replace(0.0, np.nan)).clip(upper=1.0)

    # Market filter with a 2% band around the 200-day average to avoid flicker.
    mkt = bars["mkt_close"].astype(float)
    ratio = (mkt / mkt.rolling(200, min_periods=100).mean()).to_numpy()

    t = tstat.to_numpy()
    s = size.to_numpy()
    out = np.zeros(len(bars))
    holding = False
    healthy = False
    level = 0.0

    for i in range(len(bars)):
        if np.isfinite(ratio[i]):
            if ratio[i] > 1.01:
                healthy = True
            elif ratio[i] < 0.99:
                healthy = False

        if not np.isfinite(t[i]) or not np.isfinite(s[i]):
            holding = False
        elif holding:
            holding = t[i] > EXIT
        else:
            holding = t[i] > ENTER

        if not holding:
            level = 0.0
            out[i] = 0.0
            continue

        want = s[i] * (1.0 if healthy else 0.30)
        # Resize only when the target has moved by a clear margin.
        if level == 0.0 or abs(want - level) >= 0.8 * STEP:
            level = min(1.0, max(STEP, np.round(want / STEP) * STEP))
        out[i] = level

    return pd.Series(out, index=bars.index)
