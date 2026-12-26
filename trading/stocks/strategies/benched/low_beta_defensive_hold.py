"""low_beta_defensive_hold: Leverage-constrained investors overpay for high-beta stocks, so low-beta ones earn more per unit of risk. This forecasts no price direction: hold a stock only while its one-year beta to SPY is low, reviewed monthly."""

import numpy as np
import pandas as pd

# The last three rejects all assumed a stock's own recent price or volume move
# predicts its next move. This drops that premise. It selects on risk character
# only (sensitivity to the market), with no dip, breakout or momentum condition.

BETA_WINDOW = 252
MIN_OBS = 189
ENTER_BELOW = 0.80
EXIT_ABOVE = 0.95


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Three-day returns soften the effect of stale or noisy single-day co-movement.
    stock = bars["close"].pct_change(3)
    market = bars["mkt_close"].pct_change(3)

    cov = stock.rolling(BETA_WINDOW, min_periods=MIN_OBS).cov(market)
    var = market.rolling(BETA_WINDOW, min_periods=MIN_OBS).var()
    beta = (cov / var.replace(0.0, np.nan)).to_numpy()

    # Review on the first session of each month (known on that day itself).
    month = pd.Series(bars.index.month, index=bars.index)
    review = (month != month.shift(1)).to_numpy()

    position = np.zeros(len(bars))
    holding = False
    for i in range(len(bars)):
        if review[i] and np.isfinite(beta[i]):
            if not holding and beta[i] < ENTER_BELOW:
                holding = True
            elif holding and beta[i] > EXIT_ABOVE:
                holding = False
        position[i] = 1.0 if holding else 0.0

    return pd.Series(position, index=bars.index)
