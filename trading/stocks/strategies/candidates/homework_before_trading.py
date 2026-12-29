"""homework_before_trading: Hold a half position in a company while its readers show up before its traders: busy Wikipedia days are followed by busy trading more than they follow it.
People who read first and buy later are slow new owners; reading after the fact is just gawking."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    flat = pd.Series(0.0, index=bars.index)
    if "sig_wiki_views" not in bars.columns:
        return flat

    week = 5        # compare each day with the same weekday a week earlier
    memory = 126    # about half a year of habit
    size = 0.5      # half position to limit drawdown

    views = bars["sig_wiki_views"].where(bars["sig_wiki_views"] > 0)
    volume = bars["volume"].where(bars["volume"] > 0)
    reading = np.log(views).diff(week)
    trading = np.log(volume).diff(week)

    # The views value on row t was read on day t-1.
    # Against volume on row t: reading came one day before trading.
    reading_first = reading.rolling(memory, min_periods=memory // 2).corr(trading)
    # Against volume on row t-2: trading came one day before reading.
    trading_first = reading.rolling(memory, min_periods=memory // 2).corr(trading.shift(2))

    homework = (reading_first > trading_first) & (reading_first > 0)
    # Majority vote over the past week, so one odd day does not flip the position.
    steady = homework.astype(float).rolling(week).median()

    return (steady.fillna(0.0) * size).clip(0.0, 1.0)
