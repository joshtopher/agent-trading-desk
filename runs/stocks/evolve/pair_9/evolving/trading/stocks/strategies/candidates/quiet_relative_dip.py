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

    # A single very bad day usually means news (earnings, guidance): skip those
    worst_day = excess.rolling(5).min() / vol
    volume_ratio = bars["volume"].rolling(5).max() / bars["volume"].rolling(60).median().shift(5)
    quiet = (worst_day > -2.5) & (volume_ratio < 2.5)

    stock_up = close > close.rolling(200).mean()
    market_up = mkt > mkt.rolling(200).mean()

    entry = ((dip < -1.25) & quiet & stock_up & market_up).to_numpy()
    bounced = (close > close.rolling(5).mean()).to_numpy()
    shock = (excess / vol < -3.0).to_numpy()

    position = np.zeros(len(bars))
    held = False
    days = 0
    for i in range(len(bars)):
        if held:
            days += 1
            if bounced[i] or shock[i] or days >= 8:
                held = False
        elif entry[i]:
            held = True
            days = 0
        position[i] = 1.0 if held else 0.0

    return pd.Series(position, index=bars.index)
