import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold stocks whose upside market capture matches or beats downside capture, sized by volatility."""
    window = 126        # about six months
    exit_gap = 0.2      # how far down capture may exceed up capture before selling
    target_vol = 0.015  # daily volatility that earns a full position
    resize_step = 0.2   # smallest size change worth trading

    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()
    min_obs = window // 4

    def capture(days: pd.Series) -> pd.Series:
        """Average stock return over average market return on the chosen days."""
        stock = ret.where(days).rolling(window, min_periods=min_obs).mean()
        market = mkt.where(days).rolling(window, min_periods=min_obs).mean()
        return stock / market.replace(0.0, np.nan)

    # Positive means the stock keeps more of the gains than it takes of the losses
    edge = capture(mkt > 0) - capture(mkt < 0)

    vol = ret.rolling(window, min_periods=min_obs).std()
    size = (target_vol / vol.replace(0.0, np.nan)).clip(upper=1.0)

    edge_v = edge.to_numpy()
    size_v = size.to_numpy()

    out = np.zeros(len(bars))
    held = False
    pos = 0.0
    for i in range(len(bars)):
        e, s = edge_v[i], size_v[i]
        if np.isnan(e) or np.isnan(s):
            held, pos = False, 0.0
            continue

        # Band between entry and exit keeps turnover low
        if not held and e >= 0.0:
            held = True
            pos = s
        elif held and e < -exit_gap:
            held = False
            pos = 0.0
        elif held and abs(s - pos) > resize_step:
            pos = s

        out[i] = pos

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
