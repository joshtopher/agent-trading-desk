import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float)

    ret = close.pct_change()
    mret = mkt.pct_change()

    # Stock's 5-day return left over after its market beta
    beta = ret.rolling(252, min_periods=126).cov(mret) / mret.rolling(252, min_periods=126).var()
    beta = beta.clip(0.0, 3.0)
    resid5 = close.pct_change(5) - beta * mkt.pct_change(5)

    # Change in market volatility over the same 5 days
    mvol = mret.rolling(21, min_periods=15).std()
    vol_shock = mvol.diff(5)

    # Slow exposure of the residual to volatility shocks
    exposure = resid5.rolling(378, min_periods=126).corr(vol_shock)
    # SPY itself has no residual: treat it (and warm-up) as neutral
    has_resid = resid5.rolling(378, min_periods=126).std() > 1e-4
    exposure = exposure.where(has_resid, 0.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Negative exposure (hurt by rising volatility) earns a larger position
    tilt = (0.65 - 2.0 * exposure).clip(0.25, 1.0)

    # Market state: trim in downtrends and in unusually volatile markets
    trend_ok = mkt >= mkt.rolling(200, min_periods=100).mean()
    stressed = mvol > 1.5 * mvol.rolling(252, min_periods=126).median()
    scale = pd.Series(1.0, index=bars.index)
    scale = scale.where(trend_ok | mkt.rolling(200, min_periods=100).mean().isna(), 0.7)
    scale = scale.where(~stressed, scale * 0.7)

    # Mild cut for very volatile names to limit drawdowns
    own_vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252)
    own_scale = np.sqrt((0.40 / own_vol).clip(upper=1.0)).fillna(1.0)

    raw = (tilt * scale * own_scale).clip(0.0, 1.0)
    smooth = raw.rolling(5, min_periods=1).mean()

    # Hold the position until the target moves enough, to save costs
    out = np.zeros(len(bars))
    held = 0.0
    for i, target in enumerate(smooth.to_numpy()):
        if np.isfinite(target) and abs(target - held) >= 0.15:
            held = float(np.clip(np.round(target * 10) / 10, 0.0, 1.0))
        out[i] = held

    return pd.Series(out, index=bars.index)
