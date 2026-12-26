import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: a narrow, mostly-flat selection can earn enough.
    # Here every stock is held, and multi-year relative losers get more.
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()
    mret = mkt.pct_change()

    # Return relative to the market, excluding the most recent 6 months,
    # over up to 2.5 years (at least 1 year of history needed).
    rel = np.log1p(ret) - np.log1p(mret)
    old = rel.shift(126)
    total = old.rolling(630, min_periods=252).sum()
    count = old.rolling(630, min_periods=252).count()
    noise = old.rolling(630, min_periods=252).std()
    score = total / (noise * np.sqrt(count)).replace(0.0, np.nan)

    # 1 for a deep old laggard, 0 for a big old winner, 0.5 if unknown.
    laggard = (0.5 - 0.4 * score).clip(0.0, 1.0).fillna(0.5)

    # Has the selling stopped? Relative strength over the last 6 months.
    recent = rel.rolling(126, min_periods=63).sum()
    healed = ((recent > -0.05) | (close > close.rolling(100, min_periods=50).mean()))
    healed = healed.astype(float)

    base = 0.30 + 0.60 * laggard * healed + 0.10 * healed

    # Risk sizing: the stock's own volatility.
    vol = ret.rolling(63, min_periods=20).std()
    size = (0.016 / vol).clip(upper=1.0).fillna(0.5)

    # Market risk: cut when SPY volatility is high against its own past.
    mvol = mret.rolling(20, min_periods=10).std()
    typical = mvol.rolling(252, min_periods=60).median()
    calm = (typical / mvol).clip(0.35, 1.0).fillna(0.7)

    target = (base * size * calm).clip(0.0, 1.0).fillna(0.0)

    # Trade only on meaningful changes to keep costs low.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, v in enumerate(values):
        if abs(v - held) >= 0.10:
            held = v
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
