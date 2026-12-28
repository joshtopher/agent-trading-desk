import numpy as np
import pandas as pd

# Dropped assumption from recent rejects: that the shape of a price path alone
# (a dip, a curve, a volatility beta) says enough. Here the question is who was
# watching when the return was earned.


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()
    mret = mkt.pct_change()
    excess = ret - mret

    score = pd.Series(0.0, index=bars.index)
    if "sig_wiki_views" in bars.columns:
        views = np.log(bars["sig_wiki_views"].where(bars["sig_wiki_views"] > 0))
        # Compare with the same stock's recent norm (past values only).
        abnormal = views - views.rolling(63, min_periods=40).median().shift(1)
        loud_cut = abnormal.rolling(126, min_periods=60).quantile(0.7)

        # The value on row t is the views of the previous day, so it is paired
        # with the previous day's return. No future row is needed.
        past_excess = excess.shift(1)
        known = abnormal.notna() & loud_cut.notna() & past_excess.notna()
        loud = known & (abnormal > loud_cut)
        quiet = known & ~loud

        quiet_mean = past_excess.where(quiet).rolling(126, min_periods=50).mean()
        loud_mean = past_excess.where(loud).rolling(126, min_periods=15).mean()

        noise = excess.rolling(126, min_periods=60).std().replace(0.0, np.nan)
        # Each part is a t-like statistic, so neither is swamped by its day count.
        quiet_t = quiet_mean / noise * np.sqrt(88.0)
        loud_t = loud_mean / noise * np.sqrt(38.0)
        score = (quiet_t - 0.6 * loud_t).rolling(5, min_periods=1).mean()
        score = score.fillna(0.0)

    weight = 0.62 + 0.36 * np.tanh(score / 1.3)

    # Market risk control: smaller when SPY is volatile or below its long average.
    mkt_vol = mret.rolling(20, min_periods=10).std() * np.sqrt(252)
    vol_scale = (0.16 / mkt_vol).clip(lower=0.35, upper=1.0).fillna(0.7)
    long_avg = mkt.rolling(200, min_periods=100).mean()
    trend_scale = pd.Series(1.0, index=bars.index).mask(mkt < long_avg, 0.7)

    # Very volatile single names get less capital.
    own_vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    own_scale = (0.40 / own_vol).clip(lower=0.5, upper=1.0).fillna(0.7)

    position = weight * vol_scale * trend_scale * own_scale
    # Coarse steps keep turnover and costs low.
    position = (position * 8).round() / 8
    return position.fillna(0.0).clip(0.0, 1.0)
