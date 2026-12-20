"""fed_easing_bias_dip_snapback: In uptrends (close > 200d SMA), a 1.5-sd stretch below the 20d mean that is also a 3-day low snaps back, mainly when Polymarket odds show the Fed leaning to ease (cut odds > hike odds) so policy isn't adding pressure.
Exit at the 20d mean or after 6 days."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    sma200 = close.rolling(200).mean()
    mean20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    z = (close - mean20) / sd20
    low3 = close <= close.rolling(3).min()

    cut = bars["sig_poly_fed_cut"].fillna(0.0) if "sig_poly_fed_cut" in bars else pd.Series(0.0, index=bars.index)
    hike = bars["sig_poly_fed_hike"].fillna(0.0) if "sig_poly_fed_hike" in bars else pd.Series(0.0, index=bars.index)
    easing = (cut >= hike) & (hike < 0.3)

    entry = ((close > sma200) & (z < -1.5) & low3 & easing).fillna(False).values
    exit_ = (close >= mean20).fillna(False).values

    n = len(close)
    pos = np.zeros(n)
    held = 0
    inpos = False
    for i in range(n):
        if inpos:
            held += 1
            if exit_[i] or held >= 6:
                inpos = False
        if not inpos and entry[i]:
            inpos = True
            held = 0
        pos[i] = 1.0 if inpos else 0.0
    return pd.Series(pos, index=bars.index)
