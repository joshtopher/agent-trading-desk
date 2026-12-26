import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise from recent rejects: a cautious, thinly sized book still
    # earns enough. This one keeps a large core holding and tilts around it.
    close = bars["close"]
    ret = close.pct_change()

    vol = ret.rolling(63, min_periods=20).std()
    z = (ret / vol.shift(1).replace(0, np.nan)).clip(-3, 3)

    tilt = pd.Series(0.0, index=bars.index)
    if "sig_wiki_views" in bars.columns:
        views = np.log1p(bars["sig_wiki_views"].astype(float).clip(lower=0))
        # Attention surge relative to the article's own recent normal level
        normal = views.rolling(63, min_periods=30).median()
        surge = (views - normal).clip(lower=0, upper=2.0)

        # Views on row t describe the previous day, so pair them with that day's move
        move = z.shift(1)
        valid = surge.notna() & move.notna()
        weight = surge.where(valid)
        paired = (surge * move).where(valid)

        total = weight.rolling(252, min_periods=100).sum()
        asym = paired.rolling(252, min_periods=100).sum() / total.replace(0, np.nan)

        # Negative asym: crowds arrive on falls (own more). Positive: on rallies (own less).
        tilt = (-asym / 0.45).clip(-1, 1).fillna(0.0)

    base = 0.65 + 0.35 * tilt

    # Mild risk sizing: only the wilder stocks are scaled down
    risk = (0.020 / vol).clip(upper=1.0).pow(0.6).fillna(0.6)

    # Trim when the market is below its long average
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    market = pd.Series(np.where(weak, 0.6, 1.0), index=bars.index)

    target = (base * risk * market).ewm(span=10, adjust=False).mean()

    # Coarse steps keep turnover and costs low
    position = (target * 10).round() / 10
    return position.clip(0.0, 1.0).fillna(0.0)
