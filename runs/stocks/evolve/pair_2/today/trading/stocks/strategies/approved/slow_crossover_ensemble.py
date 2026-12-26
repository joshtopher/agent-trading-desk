import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)

    # Typical daily price move, used to measure each trend against its own noise.
    noise = close.diff().ewm(span=36, min_periods=20).std().replace(0.0, np.nan)

    # Slow moving-average spreads. The scalars put the three speeds on a
    # comparable footing (about 1.0 for an average-strength trend).
    speeds = ((16, 64, 0.375), (32, 128, 0.265), (64, 256, 0.187))
    total = pd.Series(0.0, index=bars.index)
    for fast, slow, scalar in speeds:
        spread = (close.ewm(span=fast, adjust=False).mean()
                  - close.ewm(span=slow, adjust=False).mean())
        total = total + (spread / noise * scalar).clip(lower=-2.0, upper=2.0)
    strength = (total / len(speeds)).clip(lower=0.0, upper=1.0)

    # Volatility sizing: full size at or below 25% annualised volatility.
    vol = close.pct_change().rolling(60, min_periods=40).std() * np.sqrt(252)
    size = (0.25 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    # Market state: reduced exposure while SPY is under its long average.
    mkt = bars["mkt_close"].astype(float).ffill()
    mkt_up = mkt > mkt.rolling(200, min_periods=100).mean()
    gate = pd.Series(np.where(mkt_up, 1.0, 0.3), index=bars.index)

    target = (strength * size * gate).fillna(0.0).to_numpy()

    # Trade buffer: change the position only when the target moves materially.
    out = np.zeros(len(target))
    held = 0.0
    for i in range(len(target)):
        if i < 128:
            continue
        goal = target[i]
        if goal < 0.08:
            held = 0.0
        elif abs(goal - held) >= 0.2 or (held == 0.0 and goal >= 0.2):
            held = goal
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
