import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # The last three rejections relied on narrow timed windows (dips, month turn)
    # paying enough after costs. This one stays invested and moves slowly.
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Trailing clip so that one extreme day cannot dominate a third-moment estimate.
    ret_cap = 3.0 * ret.rolling(252, min_periods=60).std()
    mkt_cap = 3.0 * mkt.rolling(252, min_periods=60).std()
    r = ret.clip(lower=-ret_cap, upper=ret_cap)
    m = mkt.clip(lower=-mkt_cap, upper=mkt_cap)

    r_dm = r - r.rolling(252, min_periods=126).mean()
    m_dm = m - m.rolling(252, min_periods=126).mean()

    m_var = (m_dm ** 2).rolling(252, min_periods=126).mean()
    beta = (r_dm * m_dm).rolling(252, min_periods=126).mean() / m_var.replace(0, np.nan)
    resid = r_dm - beta * m_dm

    # Standardised coskewness of the market-residual return with squared market moves.
    resid_vol = np.sqrt((resid ** 2).rolling(252, min_periods=126).mean())
    resid_vol = resid_vol.where(resid_vol > 1e-4)  # SPY itself has no residual
    coskew = (resid * m_dm ** 2).rolling(252, min_periods=126).mean() / (
        resid_vol * m_var.replace(0, np.nan)
    )
    coskew = coskew.ewm(span=42, adjust=False, ignore_na=True).mean()

    # Negative coskewness earns a larger position; unknown is neutral.
    tilt = (0.5 - 1.6 * coskew).clip(0.0, 1.0).fillna(0.5)

    # Risk control: size by the stock's own volatility.
    vol = ret.ewm(span=42, adjust=False, min_periods=20).std()
    own_scale = (0.017 / vol).clip(upper=1.0)

    # Cut exposure when market volatility is high against its own past year.
    mkt_fast = mkt.ewm(span=20, adjust=False, min_periods=20).std()
    mkt_slow = mkt.rolling(252, min_periods=60).std()
    mkt_scale = (mkt_slow / mkt_fast).clip(lower=0.4, upper=1.0).fillna(1.0)

    target = (0.15 + 0.8 * tilt) * own_scale * mkt_scale
    # Coarse steps avoid paying costs on tiny changes.
    target = (target * 10).round() / 10
    return target.fillna(0.0).clip(0.0, 1.0)
