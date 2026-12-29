"""sunday_readers_share: Buy a company when more people than usual look it up on Sunday compared with working days, over several weekends.
Sunday readers are likely shoppers, job seekers and savers with free time, so their curiosity may show demand before Wall Street prices it."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    flat = pd.Series(0.0, index=bars.index)
    if "sig_wiki_views" not in bars.columns:
        return flat

    views = bars["sig_wiki_views"].astype(float)
    day = bars.index.dayofweek

    # A Monday bar carries Sunday's views; Tuesday to Friday bars carry working-day views.
    sunday = views[day == 0]
    working = views[(day >= 1) & (day <= 4)].rolling(4).median()
    working = working.reindex(bars.index).ffill()

    share = sunday / working.reindex(sunday.index).replace(0.0, np.nan)
    usual = share.rolling(52, min_periods=26).median()
    leisurely = (share > usual).astype(float)

    # Position = fraction of the last 4 weekends with more Sunday reading than usual.
    score = leisurely.rolling(4).mean()
    position = score.reindex(bars.index).ffill().fillna(0.0)
    return position.clip(0.0, 1.0)
