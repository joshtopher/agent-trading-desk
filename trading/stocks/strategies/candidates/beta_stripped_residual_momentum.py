"""beta_stripped_residual_momentum: Momentum from a stock's own news, with market beta stripped out, persists more steadily than raw returns, which lean on market swings.
Hold while the past year's beta-adjusted gain (skipping the last month) is large relative to its noise; review monthly."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Beta from the past year of daily returns (trailing only).
    var = mkt.rolling(252, min_periods=189).var()
    beta = ret.rolling(252, min_periods=189).cov(mkt) / var.where(var > 0)

    # Daily return not explained by the market. Alpha is deliberately left in.
    resid = ret - beta.shift(1) * mkt

    # Past 11 months of residuals, skipping the latest month (short-term reversal).
    past = resid.shift(21)
    total = past.rolling(231, min_periods=189).sum()
    noise = past.rolling(231, min_periods=189).std()
    count = past.rolling(231, min_periods=189).count()
    score = total / (noise.where(noise > 1e-6) * np.sqrt(count))

    s = score.to_numpy()
    months = bars.index.month
    pos = np.zeros(len(bars))
    holding = 0.0
    for i in range(1, len(bars)):
        # Review only on the first trading day of each month.
        if months[i] != months[i - 1]:
            if np.isnan(s[i]):
                holding = 0.0
            elif s[i] > 0.7:
                holding = 1.0
            elif s[i] < 0.2:
                holding = 0.0
        pos[i] = holding

    return pd.Series(pos, index=bars.index)
