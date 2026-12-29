import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: that dips or quiet, neglected spells are good entries.
    # Here exposure is added only as price strength is confirmed.
    close = bars["close"].astype(float)
    market = bars["mkt_close"].astype(float)

    daily = close.pct_change()
    vol = daily.ewm(span=40, min_periods=30).std()

    # Trend strength at three speeds: the gap between a fast and a slow
    # exponential average, measured in units of the stock's own daily noise.
    # Each speed has separate on and off levels, so it does not flicker.
    votes = np.zeros(len(bars))
    for fast, slow in ((8, 32), (16, 64), (32, 128)):
        fast_avg = close.ewm(span=fast, min_periods=fast).mean()
        slow_avg = close.ewm(span=slow, min_periods=slow).mean()
        noise = vol * np.sqrt((slow - fast) / 2.0)
        strength = ((fast_avg / slow_avg - 1.0) / noise).to_numpy()

        state = 0.0
        for i, s in enumerate(strength):
            if np.isnan(s):
                state = 0.0
            elif s > 0.5:
                state = 1.0
            elif s < 0.0:
                state = 0.0
            votes[i] += state

    agreement = votes / 3.0

    # Volatility sizing: full size only for stocks near 20% annual volatility.
    annual_vol = (vol * np.sqrt(252)).to_numpy()
    size = np.clip(0.20 / np.maximum(annual_vol, 1e-6), 0.0, 1.0)

    # Market state: cut exposure when SPY is under its long average.
    market_avg = market.rolling(200, min_periods=100).mean()
    healthy = (market > market_avg * 0.99).to_numpy()
    market_scale = np.where(healthy, 1.0, 0.35)

    target = np.nan_to_num(agreement * size * market_scale)

    # Trade only on a meaningful change, to keep costs low.
    position = np.zeros(len(bars))
    held = 0.0
    for i, t in enumerate(target):
        if t == 0.0:
            held = 0.0
        elif held == 0.0 or abs(t - held) > 0.15:
            held = t
        position[i] = held

    return pd.Series(position, index=bars.index).clip(0.0, 1.0)
