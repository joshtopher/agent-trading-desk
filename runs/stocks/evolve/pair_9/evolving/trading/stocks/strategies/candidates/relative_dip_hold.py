import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Daily return in excess of the market
    excess = close.pct_change() - mkt.pct_change()

    # Normal noise level, measured before the 5-day dip window so the dip does not inflate it
    vol = excess.rolling(60).std().shift(5)

    # Size of the 5-day lag behind the market, in standard deviations
    dip = excess.rolling(5).sum() / (vol * np.sqrt(5))

    stock_up = close > close.rolling(200).mean()
    market_up = mkt > mkt.rolling(200).mean()

    entry = (dip < -1.0) & stock_up & market_up

    # Hold for 10 days after the most recent entry signal
    position = entry.astype(float).rolling(10, min_periods=1).max()

    return position.fillna(0.0)
