import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    volume = bars["volume"].astype(float)
    n = len(close)

    # Volume clock: each day advances time by its volume relative to a normal day.
    normal = volume.rolling(252, min_periods=40).median()
    pace = (volume / normal.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    pace = pace.fillna(1.0).clip(0.2, 4.0)
    clock = np.cumsum(pace.to_numpy())

    log_price = np.log(close.to_numpy())
    daily = pd.Series(log_price, index=bars.index).diff()
    daily_vol = daily.rolling(63, min_periods=40).std().to_numpy()
    days = np.arange(n)

    scores = []
    for horizon in (21.0, 63.0, 126.0):
        # Last past day at least `horizon` units of trading ago (-1 if none).
        start = np.searchsorted(clock, clock - horizon, side="right") - 1
        valid = start >= 0
        safe = np.where(valid, start, 0)
        move = log_price - log_price[safe]
        span = np.maximum(days - safe, 1)
        scale = daily_vol * np.sqrt(span)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = move / scale
        z = np.where(valid & np.isfinite(z), np.clip(z, -1.0, 1.0), np.nan)
        scores.append(z)

    # NaN until all three horizons exist.
    score = pd.Series(np.mean(np.vstack(scores), axis=0), index=bars.index)
    conviction = 0.55 + 0.45 * score

    # Cap the risk each name can contribute.
    annual_vol = daily.rolling(21, min_periods=15).std() * np.sqrt(252)
    risk_scale = (0.25 / annual_vol.replace(0.0, np.nan)).clip(upper=1.0)

    target = (conviction * risk_scale).rolling(5, min_periods=1).mean()
    target = (target * 5).round() / 5
    return target.fillna(0.0).clip(0.0, 1.0)
