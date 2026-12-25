import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    r = bars["close"].pct_change()
    m = bars["mkt_close"].pct_change()
    both = r.notna() & m.notna()
    r = r.where(both)
    m = m.where(both)

    def beta(y, x, min_obs):
        roll = dict(window=252, min_periods=min_obs)
        mx = x.rolling(**roll).mean()
        my = y.rolling(**roll).mean()
        cov = (x * y).rolling(**roll).mean() - mx * my
        var = (x * x).rolling(**roll).mean() - mx * mx
        return cov / var.where(var > 0)

    down = m < 0
    full_beta = beta(r, m, 126)
    down_beta = beta(r.where(down), m.where(down), 60)

    # Extra down-market sensitivity, expressed relative to the stock's own risk
    stock_vol = r.rolling(252, min_periods=126).std()
    mkt_vol = m.rolling(252, min_periods=126).std()
    asym = (down_beta - full_beta) * mkt_vol / stock_vol.where(stock_vol > 0)
    tilt = np.tanh(asym / 0.08).fillna(0.0)

    # Volatility-scaled core, trimmed when the market itself turns turbulent
    vol = r.rolling(63, min_periods=20).std() * np.sqrt(252)
    core = (0.16 / vol.where(vol > 0)).clip(upper=0.8)

    mkt_fast = m.rolling(21, min_periods=10).std()
    mkt_slow = m.rolling(252, min_periods=60).std()
    calm = (mkt_slow / mkt_fast.where(mkt_fast > 0)).clip(0.4, 1.0).fillna(1.0)

    target = core * calm * (1.0 + 0.65 * tilt)
    target = target.rolling(10, min_periods=1).mean()
    target = (target * 10).round() / 10
    return target.fillna(0.0).clip(0.0, 1.0)
