import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped assumption: a price pattern in the stock alone earns enough after costs.
    # Here the stock selection comes from public House trade disclosures.
    index = bars.index
    close = bars["close"]
    zero = pd.Series(0.0, index=index)

    buys = bars["sig_congress_buys_30d"] if "sig_congress_buys_30d" in bars else zero
    sells = bars["sig_congress_sells_30d"] if "sig_congress_sells_30d" in bars else zero
    buys = buys.astype(float).fillna(0.0)
    sells = sells.astype(float).fillna(0.0)

    # Net balance in [-1, 1]; the +1 stops a single filing from counting as certainty.
    balance = (buys - sells) / (buys + sells + 1.0)
    # Average over two weeks so filings entering and leaving the window do not churn.
    balance = balance.rolling(10, min_periods=1).mean()

    tilt = pd.Series(0.45, index=index)  # core holding, also used with no filings
    tilt[balance > 0.10] = 0.80
    tilt[balance > 0.35] = 1.00
    tilt[balance < -0.15] = 0.20
    tilt[balance < -0.45] = 0.00

    # Market state: slow trend of SPY, required to persist for 5 days to limit whipsaw.
    mkt = bars["mkt_close"]
    above = (mkt > mkt.rolling(200, min_periods=60).mean()).astype(float)
    share = above.rolling(5, min_periods=1).mean()
    market = 0.25 + 0.75 * share

    # Risk sizing: volatile stocks get smaller positions.
    vol = close.pct_change().rolling(63, min_periods=20).std()
    size = (0.015 / vol).clip(upper=1.0).fillna(0.5)

    position = tilt * market * size

    # Coarse steps keep small volatility changes from generating trades.
    position = (position * 5.0).round() / 5.0
    return position.clip(0.0, 1.0).fillna(0.0)
