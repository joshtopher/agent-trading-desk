import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    volume = bars["volume"].astype(float)
    ret = close.pct_change()

    # Share of directional volume that traded on up days (about one quarter).
    up_vol = volume.where(ret > 0, 0.0).rolling(63, min_periods=63).sum()
    down_vol = volume.where(ret < 0, 0.0).rolling(63, min_periods=63).sum()
    up_share = up_vol / (up_vol + down_vol).replace(0, np.nan)

    # Money flow: where each close sits inside its daily range, weighted by volume.
    span = (high - low).replace(0, np.nan)
    location = (((close - low) - (high - close)) / span).fillna(0.0)
    flow = (location * volume).rolling(42, min_periods=42).sum()
    flow = flow / volume.rolling(42, min_periods=42).sum().replace(0, np.nan)

    share_score = ((up_share - 0.47) / 0.10).clip(0.0, 1.0)
    flow_score = ((flow + 0.03) / 0.13).clip(0.0, 1.0)
    evidence = 0.6 * share_score + 0.4 * flow_score

    # Inverse-volatility sizing.
    vol = ret.rolling(42, min_periods=42).std() * np.sqrt(252)
    size = (0.28 / vol.replace(0, np.nan)).clip(0.0, 1.0)

    # Trend dampers for the stock and the market.
    stock_trend = close > close.rolling(150, min_periods=60).mean()
    mkt = bars["mkt_close"]
    market_trend = mkt > mkt.rolling(200, min_periods=100).mean()
    damper = pd.Series(np.where(stock_trend, 1.0, 0.4), index=bars.index)
    damper = damper * np.where(market_trend, 1.0, 0.5)

    raw = (evidence * size * damper).fillna(0.0)

    # Smooth and move in coarse steps to limit turnover and costs.
    smooth = raw.rolling(5, min_periods=1).mean()
    position = (smooth * 5).round() / 5

    return position.clip(0.0, 1.0).fillna(0.0)
