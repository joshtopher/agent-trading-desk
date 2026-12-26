import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped premise: a selective, stock-level filter with little exposure earns enough.
    # Here the book is always partly invested; only the mix of beta changes.
    ret = bars["close"].pct_change()
    mret = bars["mkt_close"].pct_change()

    # Slow beta to the market, shrunk toward 1 to limit estimation noise.
    cov = ret.rolling(252, min_periods=126).cov(mret)
    var = mret.rolling(252, min_periods=126).var()
    beta = 0.8 * (cov / var.replace(0.0, np.nan)) + 0.2

    # Market volatility now against its own half-year level.
    fast = mret.ewm(span=15, min_periods=15).std()
    slow = mret.rolling(126, min_periods=63).std()
    ratio = fast / slow.replace(0.0, np.nan)
    # 1 = volatility has settled, 0 = volatility is flaring.
    calm = ((1.25 - ratio) / 0.5).clip(0.0, 1.0)

    high = ((beta - 0.7) / 0.8).clip(0.0, 1.0)

    calm_weight = 0.35 + 0.65 * high
    stress_weight = 0.45 * (1.0 - high)
    raw = calm * calm_weight + (1.0 - calm) * stress_weight

    # Cap the risk any one stock can contribute.
    vol = ret.rolling(63, min_periods=42).std()
    size = (0.017 / vol.replace(0.0, np.nan)).clip(0.25, 1.0)

    target = (raw * size).rolling(5, min_periods=1).mean()

    # Trade only on meaningful changes, to keep costs low.
    values = target.to_numpy(dtype=float)
    out = np.zeros(len(values))
    held = 0.0
    for i, v in enumerate(values):
        if np.isfinite(v) and (abs(v - held) >= 0.12 or (v < 0.03 and held > 0.0)):
            held = 0.0 if v < 0.03 else v
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
