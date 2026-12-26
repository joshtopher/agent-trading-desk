"""quiet_idiosyncratic_risk_hold: Stocks earn poor risk-adjusted returns when their company-specific risk is high, as disagreement and speculation inflate prices. Hold only while volatility unexplained by SPY is low versus the stock's own past two years; no price-direction signal, reviewed monthly."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    stock = bars["close"].pct_change()
    market = bars["mkt_close"].pct_change()

    # Volatility left over after removing the market's part (63-day regression on SPY)
    window = 63
    var_s = stock.rolling(window).var()
    var_m = market.rolling(window).var()
    cov = stock.rolling(window).cov(market)
    resid_var = (var_s - cov ** 2 / var_m.where(var_m > 0)).clip(lower=0)
    resid_vol = np.sqrt(resid_var)

    # SPY against itself has no company-specific risk, only rounding noise: keep it flat
    resid_vol = resid_vol.where(resid_vol > 1e-4)

    # Where today's value sits within the stock's own trailing two years
    pct = resid_vol.rolling(504, min_periods=252).rank(pct=True)

    # Decide only on the first bar of each month (known on that day)
    month = pd.Series(bars.index.year * 12 + bars.index.month, index=bars.index)
    review = month != month.shift(1)

    position = np.zeros(len(bars))
    held = 0.0
    values = pct.to_numpy()
    is_review = review.to_numpy()
    for i in range(len(bars)):
        if is_review[i]:
            value = values[i]
            if np.isnan(value):
                held = 0.0
            elif value <= 0.35:
                held = 1.0
            elif value > 0.60:
                held = 0.0
            # between the two thresholds, keep the current position
        position[i] = held

    return pd.Series(position, index=bars.index)
