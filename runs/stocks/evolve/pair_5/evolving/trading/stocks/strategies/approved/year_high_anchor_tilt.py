import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: no event or entry trigger. Exposure is a slow, continuous function
    # of how far the stock sits below its 52-week high, measured in its own
    # volatility units so that the tilt is not just a preference for quiet names.
    close = bars["close"]
    ret = close.pct_change()

    year_high = close.rolling(252, min_periods=63).max()
    own_vol = ret.rolling(126, min_periods=42).std() * np.sqrt(252)
    gap = 1.0 - close / year_high

    # 1.0 at the high, 0.0 once the gap reaches one year of typical movement.
    nearness = (1.0 - gap / own_vol.replace(0.0, np.nan)).clip(0.0, 1.0)
    nearness = nearness.rolling(10, min_periods=1).mean()

    # Small core holding, plus a tilt toward names near their high.
    tilt = 0.2 + 0.8 * nearness ** 2

    # Market-wide risk control: cut size when SPY's recent volatility is high.
    mkt_ret = bars["mkt_close"].pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=15).std() * np.sqrt(252)
    market_scale = (0.15 / mkt_vol).clip(0.3, 1.0)

    target = (tilt * market_scale).fillna(0.0).clip(0.0, 1.0)

    # Trade in coarse steps, and only after a move of clear size, to limit costs.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, value in enumerate(values):
        if abs(value - held) >= 0.15 or value == 0.0:
            held = round(value * 10.0) / 10.0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
