import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: the reliability of a stock's own trend depends on how persistent
    # its daily returns have been. No dip entries; the book stays mostly invested.
    close = bars["close"].astype(float)
    ret = np.log(close).diff()

    # Variance ratio: variance of 5-day returns over 5x variance of 1-day returns.
    var1 = ret.rolling(252, min_periods=126).var()
    var5 = ret.rolling(5).sum().rolling(252, min_periods=126).var()
    vr = var5 / (5.0 * var1.replace(0.0, np.nan))

    # 0 = moves tend to cancel (trend is uninformative), 1 = moves reinforce.
    persistence = ((vr - 0.70) / 0.45).clip(0.0, 1.0).fillna(0.0)

    # Six-month trend, skipping the last week, in units of the stock's own risk.
    past = np.log(close.shift(5) / close.shift(131))
    vol = ret.rolling(126, min_periods=63).std()
    strength = past / (vol * np.sqrt(126)).replace(0.0, np.nan)
    direction = np.tanh(1.5 * strength).fillna(0.0)

    base = 0.65
    up_tilt = 0.35 * direction.clip(lower=0.0)
    down_tilt = 0.55 * direction.clip(upper=0.0)
    target = base + persistence * (up_tilt + down_tilt)

    # Smaller overall size when the market is below trend or turbulent.
    mkt = bars["mkt_close"].astype(float)
    mkt_ret = mkt.pct_change()
    below = mkt < mkt.rolling(200, min_periods=100).mean()
    turbulent = mkt_ret.rolling(21, min_periods=15).std() * np.sqrt(252) > 0.22
    scale = pd.Series(1.0, index=bars.index)
    scale[below | turbulent] = 0.70
    scale[below & turbulent] = 0.45
    target = (target * scale).clip(0.0, 1.0).fillna(0.0)

    # Trade only on meaningful changes to keep costs low.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if abs(want - held) >= 0.12:
            held = round(float(want) * 10.0) / 10.0
        out[i] = held
    return pd.Series(out, index=bars.index)
