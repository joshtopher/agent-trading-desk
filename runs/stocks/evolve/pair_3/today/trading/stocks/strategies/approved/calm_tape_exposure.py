import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Own the stock, sized by its risk, and step back when the market turns turbulent.

    Every input uses data up to and including day t only.
    """
    mkt = bars["mkt_close"].astype(float).ffill()
    close = bars["close"].astype(float).ffill()

    # Market volatility relative to its own typical level over the past year.
    mkt_vol = mkt.pct_change().rolling(20, min_periods=20).std()
    typical = mkt_vol.rolling(252, min_periods=60).median()
    ratio = (mkt_vol / typical).to_numpy()

    # Slow market trend, used only to decide how hard to cut.
    trend = mkt.rolling(200, min_periods=60).mean()
    gap = (mkt / trend - 1.0).to_numpy()

    # Stock risk size: smaller positions in wilder names.
    stock_vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    raw_size = (0.25 / stock_vol.replace(0.0, np.nan)).clip(0.25, 1.0).to_numpy()

    out = np.zeros(len(bars))
    stressed = False
    uptrend = True
    size = 0.0

    for i in range(len(bars)):
        r = ratio[i]
        if np.isfinite(r):
            if not stressed and r > 1.45:
                stressed = True
            elif stressed and r < 1.15:
                stressed = False

        g = gap[i]
        if np.isfinite(g):
            if g > 0.01:
                uptrend = True
            elif g < -0.02:
                uptrend = False

        s = raw_size[i]
        if np.isfinite(s) and (size == 0.0 or abs(s - size) > 0.2):
            size = s

        if stressed:
            exposure = 0.35 if uptrend else 0.0
        else:
            exposure = 1.0 if uptrend else 0.5

        out[i] = exposure * size

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
