import numpy as np
import pandas as pd


def _price_delay(stock, market, window=252, lags=4):
    """Share of market-explained variance that comes only from lagged market days."""
    cols = [market.shift(k) for k in range(lags + 1)]
    x = np.column_stack([np.ones(len(stock))] + [c.to_numpy(dtype=float) for c in cols])
    y = stock.to_numpy(dtype=float)
    valid = np.isfinite(y) & np.isfinite(x).all(axis=1)
    out = np.full(len(y), np.nan)

    for i in range(window - 1, len(y)):
        keep = valid[i - window + 1:i + 1]
        if keep.sum() < 200:
            continue
        yw = y[i - window + 1:i + 1][keep]
        xw = x[i - window + 1:i + 1][keep]
        tss = np.sum((yw - yw.mean()) ** 2)
        if tss <= 0:
            continue

        def r_squared(design):
            coef = np.linalg.lstsq(design, yw, rcond=None)[0]
            resid = yw - design @ coef
            return 1.0 - np.sum(resid ** 2) / tss

        full = r_squared(xw)
        same_day = r_squared(xw[:, :2])
        if full > 0.01:
            out[i] = min(max(1.0 - same_day / full, 0.0), 1.0)

    return pd.Series(out, index=stock.index)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float)
    ret = close.pct_change()
    mret = mkt.pct_change()

    # Slow responders get more weight. The level is comparable across stocks.
    delay = _price_delay(ret, mret).rolling(21, min_periods=1).mean()
    tilt = ((delay - 0.02) / 0.14).clip(0.0, 1.0).fillna(0.4)
    base = 0.45 + 0.55 * tilt

    # Account-level risk control: market volatility and long market trend.
    mvol = mret.rolling(21, min_periods=15).std()
    usual = mvol.rolling(504, min_periods=126).median()
    vol_scale = (usual / mvol).clip(0.45, 1.0).fillna(0.8)

    trend = mkt.rolling(200, min_periods=100).mean()
    weak = (mkt < trend)
    trend_scale = pd.Series(np.where(weak, 0.65, 1.0), index=bars.index)

    target = (base * vol_scale * trend_scale).clip(0.0, 1.0).fillna(0.0)

    # Only move when the target has shifted enough, to limit costs.
    values = target.to_numpy()
    held = np.zeros(len(values))
    current = 0.0
    for i, v in enumerate(values):
        if abs(v - current) >= 0.12:
            current = v
        held[i] = current

    return pd.Series(held, index=bars.index).clip(0.0, 1.0)
