import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped assumption: that a narrow trigger, date or screen can earn enough
    # while the account otherwise sits idle. Here a core is held in uptrends and
    # dips only change its size.
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()

    vol = ret.ewm(span=30, min_periods=20).std()
    trend_line = close.rolling(200, min_periods=120).mean()
    uptrend = close > trend_line

    # Pullback from the one-month closing high, in units of the stock's own
    # typical 10-day move, so calm and wild names are treated alike.
    high_21 = close.rolling(21, min_periods=21).max()
    depth = (1.0 - close / high_21) / (vol * np.sqrt(10))

    # Recovery: close back above the highest close of the prior 10 days.
    recovered = close > close.shift(1).rolling(10, min_periods=10).max()

    mkt_up = mkt > mkt.rolling(200, min_periods=120).mean()
    mkt_vol = mkt.pct_change().ewm(span=20, min_periods=20).std()

    # Position size falls with the stock's volatility and with market volatility.
    stock_scale = (0.016 / vol).clip(upper=1.0)
    mkt_scale = (0.010 / mkt_vol).clip(upper=1.0)

    out = np.zeros(len(bars))
    adding = False
    age = 0
    held = 0.0

    for i in range(len(bars)):
        d = depth.iloc[i]
        up = bool(uptrend.iloc[i])

        if adding:
            age += 1
            # Leave on recovery, after about two months, or if the dip turns
            # into a collapse.
            if recovered.iloc[i] or age >= 40 or d > 4.5:
                adding = False
        elif up and np.isfinite(d) and 1.5 <= d <= 3.5:
            adding = True
            age = 0

        core = 0.3 if up else 0.0
        extra = 0.7 if adding else 0.0
        target = core + extra

        s = stock_scale.iloc[i]
        m = mkt_scale.iloc[i]
        if not (np.isfinite(s) and np.isfinite(m)):
            target = 0.0
        else:
            target *= s * m
            if not mkt_up.iloc[i]:
                target *= 0.5

        # Trade only on material changes, to keep costs low.
        if target == 0.0 or abs(target - held) >= 0.15:
            held = target
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
