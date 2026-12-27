import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    mkt = bars["mkt_close"]

    # Market state: SPY versus its 150-day average, with a band to limit churn.
    avg = mkt.rolling(150, min_periods=50).mean()
    ratio = (mkt / avg).to_numpy()

    out = np.zeros(len(bars))
    market_good = True
    for i in range(len(bars)):
        r = ratio[i]
        if not np.isnan(r):
            if market_good and r < 0.98:
                market_good = False
            elif not market_good and r > 1.01:
                market_good = True

        out[i] = 0.70 if market_good else 0.25

    return pd.Series(out, index=bars.index)
