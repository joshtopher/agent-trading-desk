"""Path curvature fade.

Premise: the SHAPE of a stock's past path carries information beyond its return.
A log price that bends upward (accelerating) invites extrapolation and tends to be
overpriced; one that bends downward (a climb that is cooling, or the reverse for
slides) is chased less. The strategy stays invested rather than waiting for rare
entry events, sizes by volatility, and tilts against curvature.

Curvature is the quadratic coefficient of a least-squares fit to log price, so the
straight-line trend (ordinary momentum) is removed by construction.
"""

import numpy as np
import pandas as pd

WINDOWS = (63, 126)
VOL_WINDOW = 63
TARGET_DAILY_VOL = 0.012


def _quadratic_loading(values, n):
    """Projection of each trailing n-day window on a unit-length quadratic shape.

    The shape is orthogonal to both a constant and a straight line. The window
    ending on day t uses only days t-n+1 through t.
    """
    out = np.full(len(values), np.nan)
    if len(values) < n:
        return out
    x = np.arange(n, dtype=float)
    x -= x.mean()
    shape = x ** 2 - np.mean(x ** 2)
    shape /= np.sqrt(np.sum(shape ** 2))
    windows = np.lib.stride_tricks.sliding_window_view(values, n)
    out[n - 1:] = windows @ shape
    return out


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float).ffill()
    log_price = np.log(close.where(close > 0)).ffill()
    returns = log_price.diff()

    vol = returns.rolling(VOL_WINDOW, min_periods=20).std()
    vol = vol.clip(lower=0.004)

    values = log_price.to_numpy(dtype=float)
    scores = []
    for n in WINDOWS:
        loading = pd.Series(_quadratic_loading(values, n), index=bars.index)
        # For a random walk the loading grows in proportion to vol * n,
        # so this puts both windows and all stocks on a comparable scale.
        scores.append(loading / (vol * n * 0.1))

    # Use whichever windows are available; neutral before any are.
    score = pd.concat(scores, axis=1).mean(axis=1).fillna(0.0)
    score = score.ewm(span=10, adjust=False).mean()

    # Concave paths (negative score) get more weight, convex paths less.
    tilt = 0.55 - 0.45 * np.tanh(1.3 * score)

    size = (TARGET_DAILY_VOL / vol).clip(upper=1.0)
    position = (size * tilt).fillna(0.0).clip(0.0, 1.0)

    # Coarse steps avoid paying costs for tiny daily adjustments.
    position = (position * 10).round() / 10
    return position.astype(float)
