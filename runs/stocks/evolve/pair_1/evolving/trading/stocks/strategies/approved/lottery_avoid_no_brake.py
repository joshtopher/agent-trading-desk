import numpy as np
import pandas as pd

WINDOW = 63        # days used for both the spike measure and volatility
TOP_DAYS = 5       # number of largest daily returns averaged
RAMP = 1.5         # full weight at a spike ratio of RAMP, none at twice RAMP
VOL_TARGET = 0.18  # annualised volatility at which a position is full size
BAND = 0.15        # smallest change in target worth trading


def _top_days(returns):
    """Average of the largest daily returns in the trailing window."""
    return returns.rolling(WINDOW, min_periods=WINDOW).apply(
        lambda x: np.sort(x)[-TOP_DAYS:].mean(), raw=True
    )


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    ret = bars["close"].pct_change().fillna(0.0)
    mkt_ret = bars["mkt_close"].ffill().pct_change().fillna(0.0)

    # How lottery-like the stock is, compared with the market over the same days.
    mkt_max = _top_days(mkt_ret)
    ratio = _top_days(ret) / mkt_max.where(mkt_max > 0)

    # Full weight for market-like names, none for the most lottery-like ones.
    quality = (2.0 - ratio / RAMP).clip(0.0, 1.0)

    vol = ret.rolling(WINDOW, min_periods=WINDOW).std() * np.sqrt(252)
    size = (VOL_TARGET / vol.where(vol > 0)).clip(upper=1.0)

    raw = (quality * size).fillna(0.0).clip(0.0, 1.0)

    # Only trade when the target moves enough to be worth the cost.
    out = np.zeros(len(raw))
    held = 0.0
    for i, target in enumerate(raw.to_numpy()):
        if target < BAND / 3:
            held = 0.0
        elif abs(target - held) >= BAND:
            held = float(target)
        out[i] = held

    return pd.Series(out, index=bars.index)
