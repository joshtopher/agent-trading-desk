"""left_behind_rally_day_put: A stock that falls on a day the market rallies hard has its own sellers, who are unlikely to finish in one session; once the market's lift fades it tends to slide further.
Buy a put late that day and hold it about a week. Give up early if the stock wins back the whole drop."""

import numpy as np
import pandas as pd

STRUCTURE = "long_put"
DAYS_TO_EXPIRY = 16

MARKET_UP = 0.007     # SPY's gain on the day
STOCK_DOWN = -0.005   # the stock's loss on the same day
HOLD_DAYS = 5         # trading days held at most
DECIDE_LEFT = 45      # judge the day this many minutes before the close


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = pd.Series(bars.index.normalize(), index=bars.index)
    mkt = bars["mkt_close"].ffill()

    # SPY's last price of the previous day
    mkt_last = mkt.groupby(day).last()
    mkt_prev = day.map(mkt_last.shift(1))

    stock_ret = bars["close"] / bars["prev_close"] - 1.0
    mkt_ret = mkt / mkt_prev - 1.0

    late = bars["minutes_left"] <= DECIDE_LEFT
    first_late = late & (late.astype(int).groupby(day).cumsum() == 1)
    hit = first_late & (mkt_ret >= MARKET_UP) & (stock_ret <= STOCK_DOWN)

    # one row per day, taken at decision time
    days = pd.Index(day.unique())
    at = first_late.to_numpy()
    decided = pd.DataFrame(
        {
            "price": bars["close"].to_numpy()[at],
            "prev": bars["prev_close"].to_numpy()[at],
            "hit": hit.to_numpy()[at],
        },
        index=pd.Index(day.to_numpy()[at]),
    ).reindex(days)

    before = np.zeros(len(days))  # position carried into the day
    after = np.zeros(len(days))   # position from decision time on
    holding = False
    age = 0
    give_up = np.nan              # the close before the signal day

    rows = zip(decided["price"], decided["prev"], decided["hit"])
    for i, (price, prev, fired) in enumerate(rows):
        before[i] = float(holding)
        if fired == True:  # NaN on a day with no decision yet
            holding, age, give_up = True, 0, prev
        elif holding:
            age += 1
            if age >= HOLD_DAYS or price > give_up:
                holding = False
        after[i] = float(holding)

    pos = days.get_indexer(day)
    signal = np.where(late.to_numpy(), after[pos], before[pos])
    return pd.Series(signal, index=bars.index, dtype=float)
