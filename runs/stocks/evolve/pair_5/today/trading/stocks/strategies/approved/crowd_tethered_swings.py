import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold less of a stock when attention is unusually tied to its price swings.

    Every stock keeps a continuous position. There is no market on/off switch and
    no rare entry trigger. All windows are trailing.
    """
    close = bars["close"].astype(float)
    ret = close.pct_change()
    mkt_ret = bars["mkt_close"].astype(float).pct_change()

    # Size of the stock's own move, net of the market.
    swing = (ret - mkt_ret).abs()
    # For SPY the net move is always zero, so use its own move.
    if swing.fillna(0.0).abs().max() < 1e-9:
        swing = ret.abs()

    # Neutral score where attention data is missing.
    score = pd.Series(0.5, index=bars.index)

    if "sig_wiki_views" in bars.columns:
        views = np.log1p(bars["sig_wiki_views"].astype(float).clip(lower=0))
        # Attention surprise against its own recent norm (removes slow drift).
        surprise = views - views.rolling(42, min_periods=21).median()
        # The views value on day t counts the previous day, so pair it with
        # the previous day's price move.
        prior_swing = swing.shift(1)
        # Ranks keep one viral day from dominating the link.
        a = surprise.rolling(252, min_periods=63).rank(pct=True)
        b = prior_swing.rolling(252, min_periods=63).rank(pct=True)
        link = a.rolling(126, min_periods=63).corr(b)
        link = link.replace([np.inf, -np.inf], np.nan)
        # How high is today's link against this stock's own history?
        usual = link.rolling(504, min_periods=126).rank(pct=True)
        score = (1.0 - usual).fillna(0.5)

    # Loosely watched swings get a full weight; crowd-driven ones a small one.
    tilt = 0.2 + 0.8 * ((score - 0.15) / 0.7).clip(0.0, 1.0)

    # Volatility sizing keeps wild names from driving account drawdowns.
    vol = ret.rolling(42, min_periods=21).std() * np.sqrt(252)
    size = (0.24 / vol).clip(upper=1.0)

    target = (tilt * size).rolling(10, min_periods=1).mean()
    # Coarse steps avoid paying costs for tiny adjustments.
    target = (target * 8.0).round() / 8.0

    return target.fillna(0.0).clip(0.0, 1.0)
