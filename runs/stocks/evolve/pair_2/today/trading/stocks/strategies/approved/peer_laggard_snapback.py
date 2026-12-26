import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Where the stock stood against its peers over the past month (0 = worst).
    # Averaged over a week so one noisy day does not flip the position.
    rank = bars["xs_rank_21"].rolling(5, min_periods=1).mean().fillna(0.5)

    # Core holding plus a tilt toward recent laggards.
    target = 0.45 + 0.50 * (0.5 - rank)

    # Smaller positions in riskier stocks.
    vol = close.pct_change().rolling(63, min_periods=21).std()
    size = (0.018 / vol).clip(upper=1.0).fillna(0.5)

    # Trim when the market is both below its long average and unusually volatile;
    # trim less when only one of the two is true.
    mkt_vol = mkt.pct_change().rolling(21, min_periods=21).std()
    rough = mkt_vol > mkt_vol.rolling(252, min_periods=126).median() * 1.3
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    trim = 1.0 - 0.2 * rough.astype(float) - 0.2 * weak.astype(float)

    raw = (target * size * trim).clip(0.0, 1.0)

    # Trade only when the desired position moves enough, to keep costs down.
    values = raw.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if np.isfinite(want) and abs(want - held) >= 0.08:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
