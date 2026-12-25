import math

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    log_price = np.log(close)
    clock = pd.Series(np.arange(len(bars), dtype=float), index=bars.index)

    # Straightness of the trend: correlation of log price with time.
    # +1 is a perfectly steady rise; choppy or falling paths score near or below 0.
    scores = []
    for window in (63, 126, 252):
        corr = log_price.rolling(window, min_periods=window).corr(clock)
        corr = corr.replace([np.inf, -np.inf], np.nan).clip(-1.0, 1.0)
        score = ((corr * corr.abs()) / 0.7).clip(0.0, 1.0)
        scores.append(score.fillna(0.0))
    trend = sum(scores) / len(scores)

    # Volatility sizing from the stock's own recent daily returns.
    returns = close.pct_change()
    vol = returns.rolling(60, min_periods=20).std() * math.sqrt(252)
    size = (0.22 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    target = (size * (0.2 + 0.8 * trend)).fillna(0.0).clip(0.0, 1.0)

    # Trade only when the target has moved materially, to keep costs low.
    values = target.to_numpy()
    held = np.zeros(len(values))
    current = 0.0
    for i, value in enumerate(values):
        if abs(value - current) >= 0.12:
            current = value
        held[i] = current

    return pd.Series(held, index=bars.index).clip(0.0, 1.0)
