import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Short-window market beta and the noise we would expect in that estimate
    window = 21
    var_m = mkt.rolling(window).var()
    var_s = ret.rolling(window).var()
    cov = ret.rolling(window).cov(mkt)
    beta = cov / var_m.where(var_m > 0)
    resid_var = (var_s - beta * cov).clip(lower=0)
    noise_var = resid_var / (var_m.where(var_m > 0) * (window - 2))

    # How much beta actually moved over half a year, relative to pure noise
    moved = beta.rolling(126).var()
    expected = noise_var.rolling(126).mean()
    wander = moved / expected.where(expected > 1e-8)

    # Compare each stock only with its own past two years
    pct = wander.rolling(504, min_periods=126).rank(pct=True)

    # Graded size: full when beta is steadier than usual, none when most erratic
    stability = ((0.95 - pct) * 1.5).clip(0.0, 1.0)
    stability = stability.fillna(0.5)

    # Mild risk cap so very wild names do not dominate account drawdown
    vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252)
    cap = (0.30 / vol.where(vol > 0)).clip(upper=1.0).fillna(0.5)

    # Smooth and coarsen to keep trading costs low
    target = (stability * cap).rolling(10, min_periods=1).mean()
    target = (target * 5).round() / 5
    return target.clip(0.0, 1.0).fillna(0.0)
