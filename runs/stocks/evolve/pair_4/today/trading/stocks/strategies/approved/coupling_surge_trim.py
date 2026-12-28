import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: the CHANGE in how tightly a stock is tied to the market, relative
    # to its own past year, measures fragility. No dip entries and no price
    # direction. Every window is trailing.
    ret = bars["close"].pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Short-window correlation with the market, against its own one-year norm.
    corr = ret.rolling(42, min_periods=30).corr(mkt)
    corr = corr.replace([np.inf, -np.inf], np.nan).clip(-1.0, 1.0)
    norm = corr.rolling(252, min_periods=126).mean()
    spread = corr.rolling(252, min_periods=126).std()

    # The floor on the spread stops tiny wobbles from looking like surges
    # (it also keeps SPY, whose correlation with itself is constant, neutral).
    surge = ((corr - norm) / spread.clip(lower=0.08))
    surge = surge.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-2.0, 2.0)

    base = (0.75 - 0.3 * surge).clip(0.2, 1.0)
    base = base.ewm(span=5, adjust=False).mean()

    # Overall risk control: hold less when the market itself is turbulent.
    mkt_vol = mkt.rolling(21, min_periods=15).std() * np.sqrt(252)
    throttle = (0.16 / mkt_vol.replace(0.0, np.nan)).clip(0.35, 1.0).fillna(1.0)

    target = (base * throttle).clip(0.0, 1.0).to_numpy()

    # Only move when the target has shifted enough, to limit turnover and costs.
    out = np.zeros(len(target))
    held = 0.0
    for i, t in enumerate(target):
        if np.isfinite(t) and abs(t - held) >= 0.15:
            held = round(float(t) * 10) / 10
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
