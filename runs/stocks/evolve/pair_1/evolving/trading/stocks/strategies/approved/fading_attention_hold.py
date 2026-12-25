import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: a continuously held position, resized by how crowded the stock is,
    # rather than short entry windows timed from price dips or the calendar.
    close = bars["close"]
    index = bars.index

    # Attention: last month's typical page views against the past year's.
    if "sig_wiki_views" in bars.columns:
        views = np.log1p(bars["sig_wiki_views"].astype(float).clip(lower=0))
    else:
        views = pd.Series(np.nan, index=index)
    recent = views.rolling(21, min_periods=10).median()
    normal = views.rolling(252, min_periods=63).median()
    spread = views.rolling(252, min_periods=63).std()
    z = (recent - normal) / spread.replace(0, np.nan)
    # Quiet -> near 1, usual -> 0.65, surge -> near 0.2. Missing data is neutral.
    crowd = (0.65 - 0.45 * z.clip(-1.0, 1.0)).fillna(0.65)

    # Small tilt from House filings: net buying adds, net selling subtracts.
    if "sig_congress_buys_30d" in bars.columns and "sig_congress_sells_30d" in bars.columns:
        buys = bars["sig_congress_buys_30d"].astype(float).fillna(0.0)
        sells = bars["sig_congress_sells_30d"].astype(float).fillna(0.0)
        tilt = 0.15 * (buys - sells) / (buys + sells + 1.0)
    else:
        tilt = pd.Series(0.0, index=index)

    # Risk sizing by the stock's own volatility.
    returns = close.pct_change()
    vol = returns.rolling(63, min_periods=21).std() * np.sqrt(252)
    size = (0.20 / vol.replace(0, np.nan)).clip(upper=1.0)

    # Defensive cuts in weak market or stock trends.
    mkt = bars["mkt_close"]
    mkt_weak = mkt < mkt.rolling(200, min_periods=100).mean()
    stock_weak = close < close.rolling(200, min_periods=100).mean()
    regime = pd.Series(1.0, index=index)
    regime = regime.where(~mkt_weak, 0.5)
    regime = regime.where(~stock_weak, regime * 0.6)

    target = ((crowd + tilt).clip(0.0, 1.0) * size * regime).fillna(0.0)
    # Smooth and use coarse steps to keep turnover and costs low.
    smooth = target.ewm(span=5, adjust=False).mean()
    position = (smooth * 10).round() / 10
    return position.clip(0.0, 1.0)
