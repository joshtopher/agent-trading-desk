import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Market state: SPY versus its 150-day average, with a band to limit churn.
    avg = mkt.rolling(150, min_periods=50).mean()
    ratio = (mkt / avg).to_numpy()

    # Stock's sensitivity to the market over the past half year (past data only).
    stock_ret = close.pct_change()
    mkt_ret = mkt.pct_change()
    cov = stock_ret.rolling(126, min_periods=60).cov(mkt_ret)
    var = mkt_ret.rolling(126, min_periods=60).var()
    beta = (cov / var.replace(0.0, np.nan)).to_numpy()

    # Target size by (market state, beta tier). Tiers: 0 low, 1 middle, 2 high.
    good_size = (0.55, 0.70, 0.85)
    bad_size = (0.45, 0.25, 0.10)

    out = np.zeros(len(bars))
    market_good = True
    tier = 1
    for i in range(len(bars)):
        r = ratio[i]
        if not np.isnan(r):
            if market_good and r < 0.98:
                market_good = False
            elif not market_good and r > 1.01:
                market_good = True

        b = beta[i]
        if not np.isnan(b):
            # Separate enter and leave levels so a stock does not flip tiers daily.
            if tier == 1:
                if b > 1.25:
                    tier = 2
                elif b < 0.80:
                    tier = 0
            elif tier == 2 and b < 1.10:
                tier = 0 if b < 0.80 else 1
            elif tier == 0 and b > 0.95:
                tier = 2 if b > 1.25 else 1

        out[i] = good_size[tier] if market_good else bad_size[tier]

    return pd.Series(out, index=bars.index)
