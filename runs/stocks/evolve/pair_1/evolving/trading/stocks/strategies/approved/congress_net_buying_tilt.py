import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Volatility-sized holding, tilted by the balance of House members' filings.

    Premise: no price-based entry timing. The position is always on, and the
    only directional view comes from disclosed purchases against sales.
    All inputs are trailing, so day t uses only data up to day t.
    """
    index = bars.index
    close = bars["close"].astype(float)

    def filings(column):
        if column not in bars.columns:
            return pd.Series(0.0, index=index)
        return bars[column].astype(float).fillna(0.0)

    buys = filings("sig_congress_buys_30d")
    sells = filings("sig_congress_sells_30d")

    # Balance in (-1, 1). The constant shrinks a single filing toward zero.
    balance = (buys - sells) / (buys + sells + 1.0)
    # Average over a month so one filing entering or leaving does not whipsaw.
    balance = balance.rolling(21, min_periods=1).mean()

    # Neutral weight 0.65, up to 1.0 when net bought, down to 0.3 when net sold.
    tilt = (0.65 + 0.7 * balance).clip(0.3, 1.0)

    # Risk sizing from the stock's own volatility over about a quarter.
    returns = close.pct_change()
    vol = returns.rolling(63, min_periods=21).std() * np.sqrt(252.0)
    size = (0.20 / vol.replace(0.0, np.nan)).clip(upper=1.0)
    size = size.fillna(0.0)

    # Coarse steps keep small volatility changes from generating trades.
    target = ((size * tilt) / 0.1).round() * 0.1
    return target.clip(0.0, 1.0).fillna(0.0)
