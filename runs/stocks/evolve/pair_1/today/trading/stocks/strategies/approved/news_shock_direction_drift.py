import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Shared assumption of the last rejected ideas, now dropped: that a narrow
    # entry window, mostly flat otherwise, earns enough. This one stays invested
    # and only tilts size by the sign of recent news-like shocks.
    close = bars["close"].astype(float)
    ret = close.pct_change()
    mkt = bars["mkt_close"].astype(float)
    mret = mkt.pct_change()

    # Market-adjusted return, with beta estimated only from earlier days.
    cov = ret.rolling(252, min_periods=63).cov(mret)
    var = mret.rolling(252, min_periods=63).var()
    beta = (cov / var.where(var > 0)).shift(1).clip(0.0, 3.0).fillna(1.0)
    resid = ret - beta * mret

    # Standardise against the prior quarter. SPY has no residual, so no shocks.
    resid_std = resid.rolling(63, min_periods=42).std().shift(1)
    z = resid / resid_std.where(resid_std > 1e-6)

    # A news-like day: unusually large move on unusually heavy volume.
    volume = bars["volume"].astype(float)
    typical = volume.rolling(63, min_periods=42).median().shift(1)
    heavy = volume > 1.8 * typical
    shock = z.where((z.abs() > 2.0) & heavy, 0.0).fillna(0.0).clip(-5.0, 5.0)

    # Each shock fades linearly over about one quarter (until the next report).
    horizon = 63
    score = pd.Series(0.0, index=bars.index)
    for lag in range(horizon):
        score = score + shock.shift(lag).fillna(0.0) * (1.0 - lag / horizon)

    tilt = 0.55 + 0.45 * np.tanh(score / 2.5)

    # Risk control: size down volatile stocks and weak markets.
    vol = ret.rolling(30, min_periods=20).std()
    size = (0.015 / vol.where(vol > 0)).clip(upper=1.0)
    long_avg = mkt.rolling(200, min_periods=100).mean()
    market = pd.Series(1.0, index=bars.index).where(~(mkt < long_avg), 0.65)

    target = (tilt * size * market).fillna(0.0).clip(0.0, 1.0)

    # Coarse steps to keep trading costs low.
    stepped = (target * 8.0).round() / 8.0
    return stepped.clip(0.0, 1.0)
