import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise (shared by recent rejections): that calm, quiet conditions
    # mark a good time to hold. Here the forecast comes from how each stock has
    # historically responded, with a delay, to the market's recent moves.
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float).ffill()

    ret = np.log(close).diff()
    vol = ret.rolling(63, min_periods=42).std()
    # Return in units of the stock's own risk, known one day earlier, so that
    # a few wild days do not dominate the estimated response.
    scaled = (ret / vol.shift(1)).clip(-4.0, 4.0)

    window = 504
    min_obs = 252
    score = pd.Series(0.0, index=bars.index)
    for horizon in (5, 21, 63):
        move = np.log(mkt).diff(horizon)
        mean = move.rolling(window, min_periods=min_obs).mean()
        std = move.rolling(window, min_periods=min_obs).std()
        z = ((move - mean) / std.replace(0.0, np.nan)).clip(-2.5, 2.5)

        # Pair yesterday's market state with today's stock return: both are
        # known by today's close.
        link = z.shift(1).rolling(window, min_periods=min_obs).corr(scaled)
        link = link.replace([np.inf, -np.inf], np.nan).clip(-0.2, 0.2)

        score = score + (link * z).fillna(0.0) / 3.0

    # Mostly invested by default; the learned echo tilts the holding.
    raw = (0.6 + 8.0 * score).clip(0.0, 1.0)
    smooth = raw.ewm(span=5, adjust=False).mean()

    # Plain risk sizing: very volatile names get a smaller stake.
    annual_vol = vol * np.sqrt(252.0)
    size = (0.28 / annual_vol.replace(0.0, np.nan)).clip(upper=1.0)

    target = (smooth * size).fillna(0.0)
    # Quarter steps avoid paying costs for tiny adjustments.
    position = (target * 4.0).round() / 4.0
    return position.clip(0.0, 1.0)
