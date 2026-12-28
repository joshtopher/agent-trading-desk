import numpy as np
import pandas as pd
import math


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: what matters is HOW LONG the stock's own trend has lasted,
    # not only its direction or strength. No pullback or oversold entries.
    close = bars["close"].astype(float)
    logc = np.log(close)
    ret = logc.diff()

    # 9-month own return, measured in units of its own expected noise
    horizon = 189
    daily_vol = ret.rolling(126, min_periods=63).std()
    score = logc.diff(horizon) / (daily_vol * math.sqrt(horizon))
    score = score.rolling(5, min_periods=1).mean()

    # Trend state with a dead band, and the number of days it has lasted.
    # The age of the first observed state is unknown, so it is treated as middle-aged.
    state = 0
    age = 0
    seen_flip = False
    base = np.full(len(bars), 0.6)
    values = score.to_numpy()
    for i, s in enumerate(values):
        if np.isfinite(s):
            new_state = state
            if s > 0.2:
                new_state = 1
            elif s < -0.2:
                new_state = -1
            if new_state != state:
                seen_flip = state != 0
                state = new_state
                age = 0 if seen_flip else 126
            else:
                age += 1

        if state == 1:
            # young uptrend: full size, fading smoothly to 0.6 as it matures
            fade = min(max((age - 63) / 189.0, 0.0), 1.0)
            base[i] = 1.0 - 0.4 * fade
        elif state == -1:
            # young downtrend: mostly out; old downtrend: selling is largely done
            heal = min(max((age - 63) / 189.0, 0.0), 1.0)
            base[i] = 0.2 + 0.35 * heal

    target = pd.Series(base, index=bars.index)

    # Risk throttle: market turbulence and the stock's own extreme volatility
    mkt_ret = np.log(bars["mkt_close"].astype(float)).diff()
    mkt_vol = mkt_ret.rolling(21, min_periods=10).std() * math.sqrt(252)
    mkt_scale = (0.16 / mkt_vol).clip(lower=0.4, upper=1.0).fillna(0.8)

    own_vol = ret.rolling(63, min_periods=21).std() * math.sqrt(252)
    own_scale = np.sqrt(0.35 / own_vol).clip(lower=0.6, upper=1.0).fillna(0.8)

    target = (target * mkt_scale * own_scale).clip(0.0, 1.0)

    # Wide step band to keep turnover and costs low
    out = np.zeros(len(bars))
    held = 0.0
    for i, t in enumerate(target.to_numpy()):
        if np.isfinite(t) and abs(t - held) >= 0.15:
            held = round(float(t) * 10) / 10.0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
