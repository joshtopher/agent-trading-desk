"""lottery_spike_avoidance: Traders overpay for stocks that just showed lottery-like jumps, so those later lag (MAX effect).
Hold a stock only while its biggest up days of the past month are small for its own yearly volatility; no trend, dip or market filter."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold a stock while it has shown no lottery-like up jumps lately (MAX effect)."""
    ret = bars["close"].pct_change()

    # Average of the 3 largest daily returns in the past month.
    top_days = ret.rolling(21).apply(lambda x: np.sort(x)[-3:].mean(), raw=True)

    # The stock's own typical daily move over the past year.
    usual = ret.rolling(252, min_periods=126).std()

    jumpiness = top_days / usual.replace(0.0, np.nan)

    # Hysteresis: enter when clearly quiet on the upside, leave only when clearly
    # jumpy, so that costs are not paid on small wobbles around one threshold.
    state = pd.Series(np.nan, index=bars.index)
    state[jumpiness < 1.2] = 1.0
    state[jumpiness > 1.8] = 0.0
    state = state.ffill().fillna(0.0)

    # Less than fully invested to leave room under the drawdown limit.
    return (state * 0.7).clip(0.0, 1.0)
