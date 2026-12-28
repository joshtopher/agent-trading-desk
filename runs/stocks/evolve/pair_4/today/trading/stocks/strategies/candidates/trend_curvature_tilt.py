import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: the SHAPE of a half-year price path (straight versus bending upward)
    # matters for risk. No short-term reversal or entry timing is assumed.
    n = 126
    log_close = np.log(bars["close"])
    daily = log_close.diff()
    vol = daily.rolling(n, min_periods=n).std()

    # Orthogonal linear and quadratic terms for a fixed-length window.
    x = np.linspace(-1.0, 1.0, n)
    line = x
    bend = x ** 2 - np.mean(x ** 2)
    line_w = line / np.sum(line ** 2)
    bend_w = bend / np.sum(bend ** 2)

    slope = log_close.rolling(n, min_periods=n).apply(
        lambda y: float(np.dot(y, line_w)), raw=True
    )
    curve = log_close.rolling(n, min_periods=n).apply(
        lambda y: float(np.dot(y, bend_w)), raw=True
    )

    # Scale by the move a random walk of this volatility would typically make.
    scale = (vol * np.sqrt(n)).replace(0.0, np.nan)
    slope_z = slope / scale
    curve_z = curve / scale

    # Reward a rising path, penalize upward bending (acceleration).
    raw = 0.70 + 0.20 * np.tanh(slope_z / 0.6) - 0.35 * np.tanh(curve_z / 0.4)
    raw = raw.clip(0.1, 1.0)

    # Mild trim when market volatility is high against its own past year.
    mkt_ret = bars["mkt_close"].pct_change()
    mkt_vol = mkt_ret.rolling(21, min_periods=21).std()
    typical = mkt_vol.rolling(252, min_periods=126).median()
    ratio = (mkt_vol / typical.replace(0.0, np.nan)).fillna(1.0)
    throttle = (1.0 / ratio.clip(lower=1.0)).clip(lower=0.55)

    target = (raw.fillna(0.65) * throttle).rolling(5, min_periods=1).mean()

    # Move in steps only when the target has clearly changed, to keep costs low.
    out = np.zeros(len(target))
    held = 0.0
    for i, value in enumerate(target.to_numpy()):
        if np.isfinite(value) and abs(value - held) >= 0.15:
            held = float(np.clip(np.round(value * 5.0) / 5.0, 0.0, 1.0))
        out[i] = held

    return pd.Series(out, index=bars.index)
