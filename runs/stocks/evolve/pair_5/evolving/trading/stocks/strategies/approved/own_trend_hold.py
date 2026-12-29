import pandas as pd

TREND_DAYS = 200


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]

    # Long while the stock is above its own long-term average; flat during warm-up
    uptrend = close > close.rolling(TREND_DAYS).mean()

    return uptrend.astype(float)
