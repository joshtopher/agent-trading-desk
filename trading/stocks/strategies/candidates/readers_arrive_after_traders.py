"""readers_arrive_after_traders: Buy half a position in a stock when, over six months, busy trading tends to come a day BEFORE people look the company up, not after.
Early traders act first; the reading public shows up late, like a second crowd still walking in, and can buy from them."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    flat = pd.Series(0.0, index=bars.index)
    if "sig_wiki_views" not in bars.columns:
        return flat

    week = 5      # compare with a week earlier, so weekday habits cancel out
    window = 120  # about six months of evidence
    smooth = 20   # about a month, to avoid flipping back and forth
    size = 0.5

    # The views value on row t describes the day BEFORE row t.
    reading = np.log(bars["sig_wiki_views"].where(bars["sig_wiki_views"] > 0)).diff(week)
    trading = np.log(bars["volume"].where(bars["volume"] > 0)).diff(week)

    # Reading one day, trading the next: views on row t against volume on row t.
    read_first = reading.rolling(window).corr(trading)
    # Trading one day, reading the next: views on row t against volume two rows back.
    trade_first = reading.rolling(window).corr(trading.shift(2))

    lead = (trade_first - read_first).replace([np.inf, -np.inf], np.nan)
    lead = lead.rolling(smooth).mean()

    return flat.mask(lead > 0, size)
