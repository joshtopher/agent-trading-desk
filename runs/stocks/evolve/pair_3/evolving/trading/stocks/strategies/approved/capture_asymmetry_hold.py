import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # The last three rejects mostly sat in cash waiting for an entry event.
    # Here the position is always on, and the signal only changes its size.
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()
    mret = mkt.pct_change()

    # Up and down capture against SPY over about six months
    up = mret > 0
    down = mret < 0
    window, minimum = 126, 40
    stock_up = ret.where(up, 0.0).rolling(window, min_periods=minimum).sum()
    mkt_up = mret.where(up, 0.0).rolling(window, min_periods=minimum).sum()
    stock_down = ret.where(down, 0.0).rolling(window, min_periods=minimum).sum()
    mkt_down = mret.where(down, 0.0).rolling(window, min_periods=minimum).sum()

    up_capture = stock_up / mkt_up.replace(0.0, np.nan)
    down_capture = stock_down / mkt_down.replace(0.0, np.nan)

    # Scale the gap by overall capture so high-beta names are not favoured
    scale = (up_capture.abs() + down_capture.abs()).replace(0.0, np.nan)
    asym = ((up_capture - down_capture) / scale).ewm(span=10, adjust=False).mean()

    # Wide entry and exit bands to limit churn
    state = pd.Series(np.nan, index=bars.index)
    state[asym > 0.04] = 1.0
    state[asym < -0.04] = 0.0
    state = state.ffill().fillna(0.5)

    base = 0.45 + 0.50 * state

    # Cut size for volatile names, in coarse steps to limit small trades
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.28 / vol.replace(0.0, np.nan)).clip(0.35, 1.0).fillna(0.6)
    vol_scale = (vol_scale * 5).round() / 5

    # Market filter with a band around the 200-day average
    avg = mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.nan, index=bars.index)
    regime[mkt > avg * 1.01] = 1.0
    regime[mkt < avg * 0.98] = 0.55
    regime = regime.ffill().fillna(1.0)

    position = base * vol_scale * regime
    return position.clip(0.0, 1.0).fillna(0.0)
