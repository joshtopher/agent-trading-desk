import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Each stock's own trend decides whether it is held
    avg = close.rolling(100).mean()

    # Volatility-based position size: calmer names get more capital
    vol = close.pct_change().rolling(60).std() * np.sqrt(252)
    raw_size = (0.25 / vol).clip(upper=1.0)

    out = np.zeros(len(bars))
    holding = False
    size = 0.0

    for i in range(len(bars)):
        c = close.iloc[i]
        a = avg.iloc[i]
        s = raw_size.iloc[i]

        if np.isnan(a) or np.isnan(s):
            holding = False
        elif holding:
            # Exit only on a clear break below trend, to limit whipsaw
            if c < 0.95 * a:
                holding = False
            # Resize only on a material change, to limit costs
            elif abs(s - size) > 0.2:
                size = s
        elif c > a:
            holding = True
            size = s

        out[i] = size if holding else 0.0

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
