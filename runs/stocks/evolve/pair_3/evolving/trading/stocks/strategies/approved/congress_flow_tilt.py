import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    idx = bars.index

    def column(name):
        if name in bars.columns:
            return bars[name].astype(float).fillna(0.0)
        return pd.Series(0.0, index=idx)

    # Disclosed House activity, by filing date, remembered for about a quarter
    buys = column("sig_congress_buys_30d").rolling(63, min_periods=1).mean()
    sells = column("sig_congress_sells_30d").rolling(63, min_periods=1).mean()

    # Net lean in (-1, 1); the constant shrinks thinly traded names toward neutral
    lean = (buys - sells) / (buys + sells + 1.0)

    # Volatility cap: react to the faster of a one-month and six-month estimate
    ret = close.pct_change()
    vol_fast = ret.rolling(21, min_periods=15).std()
    vol_slow = ret.rolling(126, min_periods=40).std()
    vol = pd.concat([vol_fast, vol_slow], axis=1).max(axis=1) * np.sqrt(252)
    size = (0.25 / vol).clip(upper=1.0)

    target = (size * (0.7 + 0.9 * lean)).clip(0.0, 1.0)

    # Coarse steps to avoid paying costs on small changes
    target = (target * 8).round() / 8

    return target.fillna(0.0)
