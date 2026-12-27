import numpy as np
import pandas as pd


def _path_score(log_price, window):
    """Net move divided by distance travelled, scaled so a random walk is about N(0, 1)."""
    step = log_price.diff()
    min_obs = window // 2
    net = step.rolling(window, min_periods=min_obs).sum()
    travelled = step.abs().rolling(window, min_periods=min_obs).sum()
    count = step.rolling(window, min_periods=min_obs).count()
    efficiency = net / travelled.replace(0.0, np.nan)
    return efficiency * np.sqrt(count) * 0.8


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    log_price = np.log(bars["close"])

    # Two horizons, so one lookback does not decide the position.
    medium = _path_score(log_price, 50)
    slow = _path_score(log_price, 150)

    # Flat when the path is clearly downward, full when it is cleanly upward.
    medium_size = ((medium + 0.5) / 1.25).clip(0.0, 1.0)
    slow_size = ((slow + 0.5) / 1.25).clip(0.0, 1.0)
    size = 0.5 * medium_size + 0.5 * slow_size

    # Limit the weight of very volatile names.
    vol = log_price.diff().rolling(60, min_periods=20).std()
    cap = (0.02 / vol).clip(upper=1.0)

    # Light smoothing and coarse steps keep turnover, and so costs, low.
    target = (size * cap).ewm(span=5, adjust=False).mean()
    target = (target * 5.0).round() / 5.0

    return target.fillna(0.0).clip(0.0, 1.0)
