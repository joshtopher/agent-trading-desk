import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"].astype(float)
    ret = close.pct_change()
    mkt = bars["mkt_close"]
    mret = mkt.pct_change()

    # Company-specific move: the part of the return the market does not explain.
    beta = (ret.rolling(126, min_periods=63).cov(mret)
            / mret.rolling(126, min_periods=63).var()).shift(1)
    resid = ret - beta * mret
    resid_sd = resid.rolling(63, min_periods=40).std().shift(1)
    usual_volume = volume.rolling(63, min_periods=40).median().shift(1)

    # A "report-like" day: unusually large own move on unusually heavy volume.
    shock = ((resid.abs() > 2.0 * resid_sd)
             & (volume > 1.8 * usual_volume)).astype(float)

    # Reports recur about every 63 trading days. For each of the past four
    # quarters, check for a shock near the point that lines up with the next
    # ten or so days. All shifts are positive, so only past rows are used.
    hits = []
    for quarter in (1, 2, 3, 4):
        lag = 63 * quarter - 11
        hits.append(shock.shift(lag).rolling(11, min_periods=1).max().fillna(0.0))
    score = sum(hits) / len(hits)

    # 0 when at most one past quarter matches, 1 when three or more do.
    expected = ((score - 0.25) / 0.5).clip(0.0, 1.0)
    position = 0.35 + 0.65 * expected

    # Size by the stock's own risk, and cut back in a weak market.
    vol = ret.rolling(63, min_periods=40).std()
    size = (0.018 / vol).clip(upper=1.0)
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    market_scale = pd.Series(np.where(weak, 0.6, 1.0), index=bars.index)

    position = (position * size * market_scale).fillna(0.0)
    # Coarse steps keep small volatility drift from generating trading costs.
    position = (position * 10).round() / 10
    return position.clip(0.0, 1.0)
