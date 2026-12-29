import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Regress the stock's daily return on the market's return and its absolute
    # size over the past year:  r = a + beta * m + gamma * |m|.
    # gamma > 0: does better than its beta implies when the market moves a lot
    # in either direction. gamma < 0: does worse (concave).
    r = bars["close"].pct_change().clip(-0.15, 0.15)
    m = bars["mkt_close"].pct_change().clip(-0.15, 0.15)
    r = r.where(m.notna())
    m = m.where(r.notna())
    a = m.abs()

    window, minimum = 252, 126

    def cov(x, y):
        return x.rolling(window, min_periods=minimum).cov(y)

    v_mm = cov(m, m)
    v_aa = cov(a, a)
    v_ma = cov(m, a)
    v_rr = cov(r, r)
    c_mr = cov(m, r)
    c_ar = cov(a, r)
    n = r.rolling(window, min_periods=minimum).count()

    det = (v_mm * v_aa - v_ma ** 2).where(lambda d: d > 1e-16)
    beta = (v_aa * c_mr - v_ma * c_ar) / det
    gamma = (v_mm * c_ar - v_ma * c_mr) / det

    resid = v_rr - beta * c_mr - gamma * c_ar
    # A stock that is the market itself has no residual, so it stays neutral.
    resid = resid.where(resid > 0.01 * v_rr)
    std_err = np.sqrt(resid * v_mm / (det * n))

    # t-statistic: shrinks noisy estimates toward the neutral position.
    t_stat = (gamma / std_err).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    t_stat = t_stat.rolling(10, min_periods=1).mean()

    target = (0.5 + 0.35 * t_stat).clip(0.1, 1.0)

    # Trade only when the target moves meaningfully, to keep costs low.
    values = target.to_numpy()
    out = np.empty(len(values))
    held = 0.5
    for i, v in enumerate(values):
        if abs(v - held) >= 0.15:
            held = v
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
