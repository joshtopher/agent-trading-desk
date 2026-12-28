import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    excess = close.pct_change(fill_method=None) - mkt.pct_change(fill_method=None)

    # Market state, known at each day's close: trend (up/down) x volatility (calm/stressed)
    trend_line = mkt.rolling(100, min_periods=100).mean()
    vol = mkt.pct_change(fill_method=None).rolling(21, min_periods=21).std()
    usual_vol = vol.rolling(504, min_periods=126).median()

    up = mkt > trend_line
    calm = vol <= usual_vol
    known = trend_line.notna() & usual_vol.notna()
    state = (up.astype(float) * 2 + calm.astype(float)).where(known)

    # Each day's return belongs to the state observed the evening before
    prior_state = state.shift(1)

    # t-statistic of the stock's return over SPY on past days in today's state
    fit = pd.Series(np.nan, index=bars.index)
    for s in range(4):
        x = excess.where(prior_state == s)
        roll = x.rolling(756, min_periods=40)
        std = roll.std()
        t_stat = roll.mean() / std.where(std > 1e-8) * np.sqrt(roll.count())
        fit = fit.where(state != s, t_stat)

    tilt = (0.68 + 0.25 * fit.clip(-1.4, 1.4)).fillna(0.68)

    # Smaller overall size in stressed or falling markets
    size = (usual_vol / vol).clip(0.5, 1.0).fillna(1.0)
    size = size.where(up | trend_line.isna(), size * 0.85)

    target = (tilt * size).clip(0.0, 1.0).to_numpy()

    # Wide no-trade band to keep turnover and costs low
    out = np.zeros(len(target))
    held = 0.0
    for i, want in enumerate(target):
        if np.isfinite(want) and abs(want - held) >= 0.15:
            held = float(want)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
