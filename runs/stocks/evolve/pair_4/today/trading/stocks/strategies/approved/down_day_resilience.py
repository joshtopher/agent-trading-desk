import numpy as np
import pandas as pd


def _hold_band(x, enter, leave):
    """1.0 once x rises above enter, back to 0.0 once it drops below leave."""
    state = 0.0
    out = np.zeros(len(x))
    for i, v in enumerate(x.to_numpy()):
        if np.isfinite(v):
            if v > enter:
                state = 1.0
            elif v < leave:
                state = 0.0
        out[i] = state
    return pd.Series(out, index=x.index)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()
    mkt_ret = mkt.pct_change()

    # Resilience: average return above the market on days the market fell,
    # in units of the stock's own daily volatility.
    excess_down = (ret - mkt_ret).where(mkt_ret < 0)
    down_edge = excess_down.rolling(126, min_periods=35).mean()
    vol_long = ret.rolling(126, min_periods=60).std()
    resilience = down_edge / vol_long.replace(0.0, np.nan)
    resilient = _hold_band(resilience, -0.02, -0.12)

    # Relative strength line against the market, with a band to avoid churn.
    line = close / mkt
    gap = line / line.rolling(150, min_periods=80).mean() - 1.0
    leading = _hold_band(gap, 0.03, -0.03)

    # Small core position everywhere, more for resilient and leading names.
    target = 0.2 + 0.55 * resilient + 0.25 * leading

    # Trim while the market is in a long downtrend (banded).
    mkt_gap = mkt / mkt.rolling(200, min_periods=100).mean() - 1.0
    weak = _hold_band(-mkt_gap, 0.02, -0.01)
    target = target * (1.0 - 0.4 * weak)

    # Mild size cut for unusually jumpy stocks.
    vol = ret.rolling(63, min_periods=30).std()
    size = (0.022 / vol.replace(0.0, np.nan)).clip(lower=0.4, upper=1.0)
    target = (target * size.fillna(0.5)).clip(0.0, 1.0)

    # Only change the position when the target moves materially.
    held = 0.0
    out = np.zeros(len(target))
    for i, v in enumerate(target.to_numpy()):
        if np.isfinite(v) and abs(v - held) >= 0.12:
            held = v
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
