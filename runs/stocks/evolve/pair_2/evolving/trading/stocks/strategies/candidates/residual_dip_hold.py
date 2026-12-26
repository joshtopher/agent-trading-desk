import numpy as np
import pandas as pd

TREND_DAYS = 200   # long-term uptrend window
RISK_DAYS = 60     # window for market beta and residual volatility
DIP_DAYS = 5       # length of the dip
DIP_Z = 1.0        # dip size, in residual standard deviations
HOLD_DAYS = 10     # fixed holding period


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()
    mret = bars["mkt_close"].pct_change()

    # Stock-specific move: remove the part explained by the market
    half = RISK_DAYS // 2
    beta = (ret.rolling(RISK_DAYS, min_periods=half).cov(mret)
            / mret.rolling(RISK_DAYS, min_periods=half).var().replace(0, np.nan))
    resid = ret - beta * mret
    resid_vol = resid.rolling(RISK_DAYS, min_periods=half).std()
    z = resid.rolling(DIP_DAYS).sum() / (resid_vol * np.sqrt(DIP_DAYS)).replace(0, np.nan)

    uptrend = close > close.rolling(TREND_DAYS, min_periods=TREND_DAYS // 2).mean()

    entry = (uptrend & (z < -DIP_Z)).to_numpy()

    pos = np.zeros(len(bars))
    days_left = 0
    for i in range(len(bars)):
        if days_left > 0:
            days_left -= 1
        elif entry[i]:
            days_left = HOLD_DAYS
        pos[i] = 1.0 if days_left > 0 else 0.0

    return pd.Series(pos, index=bars.index)
