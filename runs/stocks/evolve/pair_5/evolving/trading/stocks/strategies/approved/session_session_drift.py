import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    open_ = bars["open"].astype(float)

    # Return earned while the market was open (overnight gaps are left out).
    session = np.log(close / open_).replace([np.inf, -np.inf], np.nan)

    def drift_score(window):
        mean = session.rolling(window, min_periods=window).mean()
        std = session.rolling(window, min_periods=window).std()
        # t-statistic of the average session return over the window
        return mean / std.replace(0.0, np.nan) * np.sqrt(window)

    # Two slow horizons, so no single lookback drives the result.
    score = 0.5 * drift_score(84) + 0.5 * drift_score(189)

    # Smooth tilt: strong session selling -> near 0.15, strong buying -> near 1.0.
    # Neutral (and warm-up) sits a little above half.
    tilt = (0.6 + 0.35 * score).clip(lower=0.15, upper=1.0).fillna(0.5)

    # Risk trim: the stock's own volatility over a quarter.
    daily = close.pct_change()
    own_vol = daily.rolling(63, min_periods=20).std() * np.sqrt(252)
    own_size = (0.30 / own_vol.replace(0.0, np.nan)).clip(upper=1.0).fillna(0.6)

    # Risk trim: market turbulence over a month.
    mkt_vol = bars["mkt_close"].astype(float).pct_change().rolling(21, min_periods=10).std() * np.sqrt(252)
    mkt_size = (0.16 / mkt_vol.replace(0.0, np.nan)).clip(lower=0.3, upper=1.0).fillna(0.7)

    target = (tilt * own_size * mkt_size).rolling(5, min_periods=1).mean()

    # Trade in coarse steps to limit costs.
    position = (target * 5.0).round() / 5.0
    return position.fillna(0.0).clip(0.0, 1.0)
