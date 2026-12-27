import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Price impact: absolute return per dollar traded (Amihud illiquidity).
    dollars = (close * bars["volume"]).replace(0, np.nan)
    # Log scale with a floor, so a few extreme days do not dominate.
    impact = np.log(ret.abs() / dollars + 1e-13)

    short = impact.rolling(21, min_periods=15).mean()
    normal = impact.rolling(252, min_periods=126).mean()
    spread = impact.rolling(252, min_periods=126).std()
    # Standard error-like scaling of a 21-day mean against its own year.
    stress = (short - normal) / (spread / np.sqrt(21))
    stress = stress.replace([np.inf, -np.inf], np.nan)

    change = stress - stress.shift(10)
    recent_peak = stress.rolling(63, min_periods=21).max()

    worsening = (stress > 1.0) & (change > 0)
    healing = (recent_peak > 1.5) & (change < 0) & (stress < recent_peak - 1.0)

    core = pd.Series(0.65, index=bars.index)
    core = core.mask(healing, 1.0)
    core = core.mask(worsening, 0.3)

    # Mild volatility scaling keeps the wildest names from dominating risk.
    vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252)
    size = np.sqrt(0.25 / vol).clip(upper=1.0).fillna(0.7)

    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    market = pd.Series(1.0, index=bars.index).mask(weak, 0.7)

    target = (core * size * market).ewm(span=5, adjust=False).mean()

    # Coarse steps avoid paying costs for tiny adjustments.
    position = (target * 8).round() / 8
    return position.fillna(0.0).clip(0.0, 1.0)
