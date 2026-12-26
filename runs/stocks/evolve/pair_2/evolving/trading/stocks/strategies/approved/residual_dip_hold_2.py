import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    BETA_WINDOW = 60    # days for beta and residual volatility
    DIP_WINDOW = 5      # days over which the dip is measured
    DIP_Z = -1.0        # how unusual the stock-specific drop must be
    TREND_WINDOW = 200  # long-term uptrend
    HOLD_DAYS = 10      # days held after the latest dip signal

    close = bars["close"]
    ret = close.pct_change()
    mret = bars["mkt_close"].pct_change()

    # Stock-specific move: remove the part explained by the market
    beta = ret.rolling(BETA_WINDOW).cov(mret) / mret.rolling(BETA_WINDOW).var()
    resid = ret - beta * mret
    resid_vol = resid.rolling(BETA_WINDOW).std()
    scale = (resid_vol * np.sqrt(DIP_WINDOW)).replace(0, np.nan)
    z = resid.rolling(DIP_WINDOW).sum() / scale

    uptrend = close > close.rolling(TREND_WINDOW).mean()
    entry = (uptrend & (z < DIP_Z)).astype(float)

    # Long while any dip signal fired within the last HOLD_DAYS bars
    return entry.rolling(HOLD_DAYS, min_periods=1).max()
