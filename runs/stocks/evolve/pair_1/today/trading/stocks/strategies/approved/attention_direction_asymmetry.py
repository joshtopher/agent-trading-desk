import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Core size: volatility scaled, always invested.
    vol = ret.rolling(40, min_periods=20).std() * np.sqrt(252)
    size = (0.22 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    corr = pd.Series(np.nan, index=bars.index)
    if "sig_wiki_views" in bars.columns:
        views = np.log1p(bars["sig_wiki_views"].astype(float))
        abnormal = views - views.rolling(60, min_periods=30).median()

        # The value on day t counts views of the previous calendar day, so pair
        # it with the previous bar's return, only when that bar was yesterday.
        dates = pd.Series(bars.index, index=bars.index)
        next_day = (dates - dates.shift(1)).dt.days == 1

        daily_vol = ret.rolling(60, min_periods=30).std()
        move = (ret / daily_vol.replace(0.0, np.nan)).clip(-3.0, 3.0).shift(1)

        x = abnormal.clip(-2.0, 2.0).where(next_day)
        y = move.where(next_day)
        corr = x.rolling(252, min_periods=100).corr(y)
        corr = corr.replace([np.inf, -np.inf], np.nan).clip(-1.0, 1.0)

    # Attention that follows gains cuts the position; attention that follows losses adds.
    tilt = (0.7 - 2.5 * corr).clip(0.1, 1.0).fillna(0.7)

    position = (size * tilt).rolling(5, min_periods=1).mean()
    position = (position * 20.0).round() / 20.0
    return position.fillna(0.0).clip(0.0, 1.0)
