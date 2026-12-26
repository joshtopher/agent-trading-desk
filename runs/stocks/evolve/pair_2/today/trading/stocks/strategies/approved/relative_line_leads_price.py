import numpy as np
import pandas as pd


def _range_position(series: pd.Series, window: int) -> pd.Series:
    """Where the latest value sits in its trailing range: 0 = low, 1 = high."""
    low = series.rolling(window, min_periods=window).min()
    high = series.rolling(window, min_periods=window).max()
    width = (high - low).where((high - low) > series.abs() * 1e-9)
    return (series - low) / width


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    market = bars["mkt_close"].astype(float).ffill()

    # Premise: the relative line turns before the price does.
    relative = close / market
    lead = _range_position(relative, 126) - _range_position(close, 126)
    lead = lead.rolling(10, min_periods=5).mean().fillna(0.0)

    # A lead counts for more than a lag of the same size only through the clip.
    tilt = (0.45 + 1.6 * lead).clip(0.0, 1.0)
    base = 0.25 + 0.65 * tilt

    # Size by the stock's own risk so no single name dominates.
    returns = close.pct_change()
    vol = returns.rolling(63, min_periods=20).std() * np.sqrt(252)
    risk_scale = (0.28 / vol).clip(0.35, 1.0).fillna(0.5)

    # Trim when the market is below its long average.
    market_avg = market.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(market < market_avg, 0.65, 1.0), index=bars.index)

    target = base * risk_scale * regime

    # Coarse steps keep small daily wiggles from turning into costly trades.
    smooth = target.ewm(span=5, adjust=False).mean()
    stepped = (smooth * 8).round() / 8

    return stepped.clip(0.0, 1.0).fillna(0.0)
