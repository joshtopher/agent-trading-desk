"""Session-versus-gap support.

Premise: how a stock's return was earned matters. Each close-to-close move is
split into the overnight gap (prior close to open) and the session move (open to
close). Stocks bought during the session, relative to their gaps, get more size;
stocks that gap up and are then sold get less.

The strategy does not rely on rare entry events: every stock is always held at
some size, and the signal only tilts that size slowly.
"""

import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    open_ = bars["open"].astype(float)
    prev_close = close.shift(1)

    gap = np.log(open_ / prev_close)
    session = np.log(close / open_)
    daily = np.log(close / prev_close)

    window = 126
    noise = daily.rolling(window, min_periods=window).std() * math.sqrt(window)
    spread = (session.rolling(window, min_periods=window).sum()
              - gap.rolling(window, min_periods=window).sum())
    score = (spread / noise.replace(0.0, np.nan)).rolling(10, min_periods=1).mean()

    # Risk sizing: volatile names get less capital.
    vol = daily.rolling(63, min_periods=20).std() * math.sqrt(252)
    size = (0.25 / vol.replace(0.0, np.nan)).clip(upper=1.0).fillna(0.5)

    # Mild market-wide brake to contain deep drawdowns, with a 2% band.
    mkt = bars["mkt_close"].astype(float)
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    ratio = (mkt / mkt_avg).to_numpy()

    score_values = score.to_numpy()
    size_values = size.to_numpy()
    out = np.zeros(len(bars))

    tilt = 0.65
    weak_market = False
    held = 0.0

    for i in range(len(bars)):
        s = score_values[i]
        if not np.isnan(s):
            # Hysteresis: enter a tier at one level, leave it at another.
            if s > 0.5:
                tilt = 1.0
            elif s < -0.75:
                tilt = 0.25
            elif (tilt == 1.0 and s < 0.1) or (tilt == 0.25 and s > -0.35):
                tilt = 0.65

        r = ratio[i]
        if not np.isnan(r):
            if r < 0.98:
                weak_market = True
            elif r > 1.01:
                weak_market = False

        target = tilt * size_values[i] * (0.55 if weak_market else 1.0)

        # Ignore small changes so costs stay low.
        if abs(target - held) >= 0.12:
            held = target

        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
