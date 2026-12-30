"""fresh_breakout_call_spread: The first close above the 8-day high after a week without one, in a firm market, often brings a moderate follow-through. A call spread suits it: cheaper than a call, and its cap sits where such moves usually end.

The trade is given up early if the market stops being firm, since the thesis no longer holds."""

import numpy as np
import pandas as pd

STRUCTURE = "bull_call_spread"
DAYS_TO_EXPIRY = 14

HIGH_DAYS = 8    # the breakout level: highest high of this many earlier days
QUIET_DAYS = 5   # no breakout on any of these earlier days
HOLD_DAYS = 6    # most sessions held; 8 + 5 + 6 stays inside the 20-day lookback
MARKET_DAYS = 10


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    day = bars.index.normalize()
    late = bars["minutes_left"] <= 30

    days = pd.Index(day.unique())
    daily_high = bars["high"].groupby(day).max().reindex(days)

    # the first bar of the last half hour is each day's decision point
    decision = bars[late]
    decision_day = decision.index.normalize()
    first = ~decision_day.duplicated()
    decision = decision[first]
    decision_day = decision_day[first]

    price = pd.Series(decision["close"].to_numpy(), index=decision_day).reindex(days)
    market = pd.Series(decision["mkt_close"].to_numpy(), index=decision_day).reindex(days)

    # only earlier days go into the level and the averages
    level = daily_high.shift(1).rolling(HIGH_DAYS, min_periods=HIGH_DAYS).max()
    broke = (price > level).astype(float)
    quiet = broke.shift(1).rolling(QUIET_DAYS, min_periods=QUIET_DAYS).max() == 0

    market_avg = market.shift(1).rolling(MARKET_DAYS, min_periods=7).mean()
    firm_market = market > market_avg

    entry = (broke == 1) & quiet & firm_market

    # held while the latest entry is recent and the market has stayed firm since
    number = pd.Series(np.arange(len(days), dtype=float), index=days)
    last_entry = number.where(entry).ffill()
    last_weak = number.where(~firm_market).ffill().fillna(-1.0)
    held = ((number - last_entry < HOLD_DAYS) & (last_entry > last_weak)).astype(float)

    # before today's decision time, yesterday's state still applies
    before = held.shift(1).fillna(0.0)

    signal = np.where(
        late.to_numpy(),
        held.reindex(day).to_numpy(),
        before.reindex(day).to_numpy(),
    )
    return pd.Series(signal, index=bars.index, dtype=float)
