import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)

    # Range edges are taken from earlier days only.
    top = bars["high"].shift(1).rolling(42).max().to_numpy()
    bottom = bars["low"].shift(1).rolling(42).min().to_numpy()
    price = close.to_numpy()

    confirm_days = 10   # a break must survive this long to count as held
    memory_days = 30    # how long a verdict keeps influencing the position
    neutral = 0.65

    base = np.full(len(price), neutral)
    up_level, up_day = np.nan, -1
    down_level, down_day = np.nan, -1
    verdict, verdict_day = neutral, -10_000

    for t in range(len(price)):
        p = price[t]

        # Judge a pending upside break.
        if up_day >= 0:
            if p < up_level:
                verdict, verdict_day, up_day = 0.2, t, -1   # failed breakout
            elif t - up_day >= confirm_days:
                verdict, verdict_day, up_day = 0.85, t, -1  # breakout held

        # Judge a pending downside break.
        if down_day >= 0:
            if p > down_level:
                verdict, verdict_day, down_day = 1.0, t, -1  # failed breakdown
            elif t - down_day >= confirm_days:
                verdict, verdict_day, down_day = 0.4, t, -1  # breakdown held

        # Register a new break of the prior range.
        if up_day < 0 and p > top[t]:
            up_level, up_day = top[t], t
        if down_day < 0 and p < bottom[t]:
            down_level, down_day = bottom[t], t

        if t - verdict_day < memory_days:
            base[t] = verdict

    # Volatility sizing: wild names get a smaller position.
    ret = close.pct_change()
    vol = ret.rolling(42, min_periods=20).std() * np.sqrt(252)
    size = (0.27 / vol).clip(0.3, 1.0)

    # Mild market-wide trim when SPY is below its long average.
    mkt = bars["mkt_close"].astype(float)
    trim = pd.Series(1.0, index=bars.index)
    trim[mkt < mkt.rolling(150, min_periods=100).mean()] = 0.65

    signal = pd.Series(base, index=bars.index) * size * trim
    signal = signal.rolling(3, min_periods=1).mean()
    return signal.fillna(0.0).clip(0.0, 1.0)
