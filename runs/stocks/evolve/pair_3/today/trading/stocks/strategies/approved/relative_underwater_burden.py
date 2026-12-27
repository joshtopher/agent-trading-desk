import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float).ffill()

    # Price ratio to the market, in logs
    rel = np.log(close) - np.log(mkt)

    # How far, and for how long, the ratio has sat below its trailing half-year peak
    under = rel - rel.rolling(126, min_periods=40).max()
    burden = np.sqrt((under ** 2).rolling(63, min_periods=40).mean())

    # Scale by the stock's own market-relative noise, so wild names are not
    # penalised just for moving more
    noise = rel.diff().rolling(126, min_periods=40).std()
    noise = noise.where(noise > 1e-6)
    ratio = burden / (noise * np.sqrt(63.0))

    # 1 = rarely under water, 0 = persistently deep under water
    score = ((1.3 - ratio) / 1.1).clip(0.0, 1.0)
    score = score.fillna(0.5)  # warm-up, and SPY against itself

    # Risk trims: the stock's own volatility and a weak market
    vol = close.pct_change().rolling(63, min_periods=20).std()
    vol_scale = (0.02 / vol).clip(0.4, 1.0).fillna(0.6)

    slow = mkt.rolling(200, min_periods=100).mean()
    market_scale = pd.Series(np.where(mkt < slow, 0.65, 1.0), index=bars.index)

    target = (0.2 + 0.7 * score) * vol_scale * market_scale
    target = target.ewm(span=5, adjust=False).mean().clip(0.0, 1.0)

    # No-trade band to limit costs
    values = target.to_numpy()
    out = np.empty(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if np.isfinite(want) and abs(want - held) >= 0.1:
            held = float(want)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
