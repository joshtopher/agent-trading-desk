import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise of the last rejected ideas: that a fixed price-only
    # trait of a stock earns enough by itself. Here the edge is timing a
    # company's own event cycle (about one report every 63 sessions).
    close = bars["close"]
    ret = close.pct_change()

    # A likely report day: overnight gap that is large for this stock,
    # together with volume well above its usual level. Baselines use only
    # earlier days, so the event day does not inflate them.
    gap = bars["open"] / close.shift(1) - 1.0
    usual_gap = gap.abs().rolling(63, min_periods=40).median().shift(1)
    usual_volume = bars["volume"].rolling(63, min_periods=40).median().shift(1)

    volume_ratio = bars["volume"] / usual_volume.replace(0, np.nan)
    gap_ratio = gap.abs() / usual_gap.replace(0, np.nan)
    candidate = ((volume_ratio > 1.7) & (gap_ratio > 3.0)).fillna(False).to_numpy()

    # Sessions since the last accepted event. Events closer than 45 sessions
    # to the previous one are treated as other news and ignored.
    since = np.full(len(bars), np.nan)
    last = None
    for i in range(len(bars)):
        if candidate[i] and (last is None or i - last >= 45):
            last = i
        if last is not None:
            since[i] = i - last
    since = pd.Series(since, index=bars.index)

    # The next report is expected near 63 sessions later (or 126 if one
    # quarter's report passed without a visible reaction).
    expected = since.between(55, 66) | since.between(118, 129)

    # Risk sizing: smaller positions in more volatile names.
    vol = ret.rolling(42, min_periods=30).std()
    size = (0.017 / vol.replace(0, np.nan)).clip(upper=1.0)

    # Weak market: index below its long average.
    mkt = bars["mkt_close"]
    market_up = mkt > mkt.rolling(150, min_periods=100).mean()

    base = pd.Series(0.3, index=bars.index)
    base = base.where(~expected, 1.0)

    position = base * size
    position = position.where(market_up, position * 0.35)

    # Coarse steps so small volatility drift does not cause trading costs.
    position = (position * 10).round() / 10
    return position.fillna(0.0).clip(0.0, 1.0)
