import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise change from the rejected ideas: no narrow entry condition and no
    # low-risk screen. Stay invested and tilt on the shape of the price path.
    close = bars["close"]
    ret = close.pct_change()
    vol = ret.rolling(63, min_periods=42).std()

    # Curvature: midpoint of the straight line from start to end of the window,
    # minus the average price actually seen. Positive = convex (late surge or
    # sharp rebound), negative = concave (early rise, then holding up).
    # It is scaled by the size expected from a random walk, so windows and
    # stocks are comparable.
    shapes = []
    for window in (42, 84, 126):
        chord = 0.5 * (close + close.shift(window - 1))
        average = close.rolling(window).mean()
        curve = (chord - average) / average
        scale = vol * np.sqrt(window / 12.0)
        shapes.append(curve / scale.replace(0.0, np.nan))

    shape = pd.concat(shapes, axis=1).mean(axis=1, skipna=False)
    shape = shape.rolling(10, min_periods=5).mean()

    tilt = (0.5 - 0.7 * shape).clip(0.0, 1.0)

    # Risk sizing: smaller positions in volatile stocks and turbulent markets.
    size = (0.016 / vol.replace(0.0, np.nan)).clip(0.25, 1.0)
    market_ret = bars["mkt_close"].pct_change()
    market_now = market_ret.rolling(21).std()
    market_usual = market_ret.rolling(252, min_periods=126).std()
    calm = (market_usual / market_now.replace(0.0, np.nan)).clip(0.4, 1.0)
    calm = calm.fillna(1.0)

    position = size * calm * (0.15 + 0.85 * tilt)

    # Coarse steps avoid paying costs for tiny daily adjustments.
    position = (position * 8).round() / 8
    return position.fillna(0.0).clip(0.0, 1.0)
