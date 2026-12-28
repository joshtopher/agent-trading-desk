import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Residual (beta-adjusted) momentum, sized by volatility.

    Premise: company-specific strength persists. Every input is a trailing
    window ending at or before day t.
    """
    close = bars["close"]
    ret = close.pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Trailing one-year beta to the market.
    cov = ret.rolling(252, min_periods=126).cov(mkt)
    var = mkt.rolling(252, min_periods=126).var()
    beta = cov / var.replace(0.0, np.nan)

    # The part of each day's return the market does not explain. The
    # intercept is deliberately left in: it is what we are measuring.
    resid = ret - beta * mkt

    # About eleven months of residuals, skipping the latest month.
    window = resid.shift(21).rolling(231, min_periods=105)
    spread = window.std()
    # A near-zero spread means the series is the market itself (SPY).
    spread = spread.where(spread > 1e-6)
    score = window.mean() / spread * np.sqrt(window.count())

    # Separate entry and exit levels keep turnover low.
    state = pd.Series(np.nan, index=bars.index)
    state[score > 0.5] = 1.0
    state[score < -0.25] = 0.0
    state = state.ffill().fillna(0.0)

    # Jumpy stocks get less.
    vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252.0)
    size = (0.25 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    # Shrink the whole book when the market itself is turbulent.
    mkt_vol = mkt.rolling(21, min_periods=15).std() * np.sqrt(252.0)
    throttle = (0.18 / mkt_vol.replace(0.0, np.nan)).clip(upper=1.0)

    position = size * (0.2 + 0.8 * state) * throttle

    # Coarse steps avoid paying costs for tiny resizes.
    position = (position * 10.0).round() / 10.0

    return position.fillna(0.0).clip(lower=0.0, upper=1.0)
