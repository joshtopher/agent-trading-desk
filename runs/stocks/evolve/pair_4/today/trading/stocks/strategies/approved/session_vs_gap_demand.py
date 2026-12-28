import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: no entry timing. Hold broadly and slowly, and tilt by WHEN a
    # stock earns its return: during the session or in the opening gap.
    close = bars["close"]
    opn = bars["open"]

    session = np.log(close / opn)
    gap = np.log(opn / close.shift(1))
    daily = np.log(close / close.shift(1))

    window = 126
    lead = (session - gap).rolling(window, min_periods=window).sum()
    noise = daily.rolling(window, min_periods=window).std() * np.sqrt(window)
    score = (lead / noise.replace(0.0, np.nan)).rolling(10, min_periods=10).mean()

    # Continuous tilt: 0.15 when gaps clearly lead, 1.0 when the session does.
    tilt = (0.6 + 0.6 * score).clip(0.15, 1.0)

    # Risk trim from the stock's own volatility.
    vol = daily.rolling(42, min_periods=42).std() * np.sqrt(252)
    size = (0.30 / vol.replace(0.0, np.nan)).clip(0.35, 1.0)

    # Risk trim from the market: long trend and short-term volatility.
    mkt = bars["mkt_close"]
    trend_ok = mkt > mkt.rolling(150, min_periods=100).mean()
    mkt_vol = np.log(mkt / mkt.shift(1)).rolling(21, min_periods=21).std() * np.sqrt(252)
    calm = mkt_vol < 0.20
    health = 0.35 + 0.40 * trend_ok.astype(float) + 0.25 * calm.astype(float)

    target = (tilt * size * health).fillna(0.0).clip(0.0, 1.0)

    # Trade only on material changes, to keep costs low.
    values = target.to_numpy()
    held = np.zeros(len(values))
    current = 0.0
    for i, want in enumerate(values):
        if abs(want - current) >= 0.2 or (want == 0.0 and current > 0.0):
            current = round(float(want) * 10.0) / 10.0
        held[i] = current

    return pd.Series(held, index=bars.index).clip(0.0, 1.0)
