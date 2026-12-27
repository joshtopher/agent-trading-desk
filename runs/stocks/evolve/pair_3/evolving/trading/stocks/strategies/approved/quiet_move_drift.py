import numpy as np
import pandas as pd

# Dropped assumption from recent rejections: that a timing rule (calendar, pullback,
# breakout) can pay for sitting in cash. Here every stock is always held, and the
# signal only changes how much.


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    excess = ret - bars["mkt_close"].pct_change()

    # Core position: smaller for volatile stocks, smaller when the market is below trend.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    core = (0.18 / vol).clip(upper=0.9).fillna(0.4)
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    core = core * np.where(weak, 0.6, 1.0)

    tilt = pd.Series(0.0, index=bars.index)
    if "sig_wiki_views" in bars.columns:
        views = np.log1p(bars["sig_wiki_views"].clip(lower=0))
        surprise = views - views.rolling(60, min_periods=30).median()

        # The value on row t counts views of the previous calendar day, so it belongs
        # to the return of row t-1, and only when the two rows are one day apart.
        dates = pd.Series(pd.to_datetime(bars.index), index=bars.index)
        next_day = dates.diff().dt.days == 1
        past = excess.shift(1).where(next_day & surprise.notna())

        quiet = past.where(surprise <= 0, 0.0).where(past.notna())
        loud = past.where(surprise > 0, 0.0).where(past.notna())
        spread = (quiet.rolling(126, min_periods=60).sum()
                  - loud.rolling(126, min_periods=60).sum())
        noise = past.rolling(126, min_periods=60).std() * np.sqrt(
            past.rolling(126, min_periods=60).count())
        score = (spread / noise.replace(0, np.nan)).rolling(10, min_periods=1).mean()
        tilt = np.tanh(score).fillna(0.0)

    position = core * (1.0 + 0.6 * tilt)
    # Coarse steps keep small wiggles from turning into costly trades.
    position = (position / 0.15).round() * 0.15
    return position.clip(0.0, 1.0).fillna(0.0)
