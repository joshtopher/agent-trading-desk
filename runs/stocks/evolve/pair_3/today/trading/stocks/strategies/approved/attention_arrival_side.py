import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    # Which side does attention arrive on?
    balance = pd.Series(0.0, index=bars.index)
    if "sig_wiki_views" in bars.columns:
        views = np.log(bars["sig_wiki_views"].where(bars["sig_wiki_views"] > 0))
        usual = views.rolling(63, min_periods=30).median()
        surge = (views - usual).clip(lower=0.0, upper=2.0)
        # The views on row t were counted the day before, so pair them
        # with the return of that earlier day (both already known at t).
        side = np.sign(ret.shift(1))
        valid = surge.notna() & side.notna()
        weighted = (surge * side).where(valid)
        total = surge.where(valid).rolling(252, min_periods=126).sum()
        raw = weighted.rolling(252, min_periods=126).sum() / total.replace(0.0, np.nan)
        # smooth so single surges entering or leaving the window matter less
        balance = raw.ewm(span=10, adjust=False).mean().fillna(0.0)

    # Attention on down days (negative balance) earns a larger position
    base = (0.6 - 1.6 * balance).clip(0.2, 1.0)

    # Risk control: lighter for wild names and in a weak market
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.28 / vol).clip(upper=1.0).fillna(0.5)

    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    mkt_scale = pd.Series(np.where(mkt < mkt_avg, 0.6, 1.0), index=bars.index)

    target = (base * vol_scale * mkt_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to limit costs
    out = np.zeros(len(target))
    held = 0.0
    for i, want in enumerate(target.to_numpy()):
        if abs(want - held) >= 0.1:
            held = round(float(want), 2)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
