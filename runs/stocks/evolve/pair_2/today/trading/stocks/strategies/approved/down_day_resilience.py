import numpy as np
import pandas as pd

# Premise: no entry timing and no short-lived trigger. Hold, for months, the stocks
# that show relative strength exactly when the market is falling.


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    ret = close.pct_change()
    mret = mkt.pct_change()
    excess = ret - mret

    # Average excess return on SPY down days, scaled by tracking noise.
    down_excess = excess.where(mret < 0).rolling(126, min_periods=35).mean()
    noise = excess.rolling(126, min_periods=100).std()
    score = down_excess / noise.replace(0.0, np.nan)

    # Wide entry/exit band to keep turnover low.
    state = pd.Series(np.nan, index=bars.index)
    state[score > 0.08] = 1.0
    state[score < -0.02] = 0.0
    state = state.ffill().fillna(0.0)

    # Resilience is not enough if the stock is in a clear slide of its own.
    long_avg = close.rolling(200, min_periods=150).mean()
    intact = pd.Series(np.nan, index=bars.index)
    intact[close > long_avg * 1.01] = 1.0
    intact[close < long_avg * 0.95] = 0.0
    intact = intact.ffill().fillna(0.0)

    # Volatility sizing in coarse steps.
    vol = ret.rolling(63, min_periods=40).std() * np.sqrt(252)
    size = (0.22 / vol.replace(0.0, np.nan)).clip(upper=1.0)
    size = (size * 4).round() / 4

    # Market downtrend: keep a reduced book.
    mkt_avg = mkt.rolling(200, min_periods=150).mean()
    regime = pd.Series(np.nan, index=bars.index)
    regime[mkt > mkt_avg * 1.01] = 1.0
    regime[mkt < mkt_avg * 0.98] = 0.35
    regime = regime.ffill().fillna(0.35)

    signal = state * intact * size * regime
    return signal.fillna(0.0).clip(0.0, 1.0)
