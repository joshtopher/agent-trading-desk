import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Stock-specific return: strip out the market using a trailing beta.
    var = mkt.rolling(120, min_periods=40).var()
    beta = ret.rolling(120, min_periods=40).cov(mkt) / var.replace(0, np.nan)
    beta = beta.clip(0.0, 3.0)
    resid = ret - beta * mkt

    # Heavy-volume days are more likely real news, so they count for less.
    volume = bars["volume"].astype(float)
    usual = volume.rolling(60, min_periods=20).median()
    quiet = (usual / volume.replace(0, np.nan)).clip(upper=1.0)
    pressure = (resid * quiet).rolling(7, min_periods=7).sum()

    noise = resid.rolling(60, min_periods=40).std()
    # SPY has essentially no residual, so it just keeps the core position.
    noise = noise.where(noise > 1e-5)
    z = (pressure / (noise * np.sqrt(7))).clip(-2.5, 2.5)

    # Average over a few days: spreads entries and cuts turnover.
    z = z.rolling(4, min_periods=1).mean().fillna(0.0)

    target = (0.40 - 0.30 * z).clip(0.0, 0.90)
    # Coarse steps avoid paying costs for tiny adjustments.
    target = (target * 8).round() / 8
    return target.fillna(0.4)
