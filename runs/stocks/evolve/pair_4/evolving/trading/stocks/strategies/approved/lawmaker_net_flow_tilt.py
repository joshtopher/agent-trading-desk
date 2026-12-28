import numpy as np
import pandas as pd

# Premise: tilt by what House members have disclosed trading, not by price patterns.
# Dropped assumption (shared by recent rejects): staying broadly long and relying on
# per-stock volatility sizing is enough to contain drawdowns. Here the whole market
# has an explicit exit instead.


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    index = bars.index

    def column(name):
        if name in bars.columns:
            return bars[name].astype(float).fillna(0.0)
        return pd.Series(0.0, index=index)

    # Each value is a trailing 30-day count; averaging over 63 sessions keeps a
    # filing relevant for about a quarter and avoids flipping on every report.
    buys = column("sig_congress_buys_30d").rolling(63, min_periods=1).mean()
    sells = column("sig_congress_sells_30d").rolling(63, min_periods=1).mean()
    total = buys + sells
    net = (buys - sells) / total.where(total > 0)

    # No filings or balanced flow: a middle weight. Clear buying: full. Clear selling: small.
    weight = pd.Series(0.5, index=index)
    weight[net > 0.15] = 1.0
    weight[net < -0.35] = 0.2

    # Market state with a band, so it does not flip around the average.
    mkt = bars["mkt_close"].astype(float)
    average = mkt.rolling(100, min_periods=20).mean()
    state = pd.Series(np.nan, index=index)
    state[mkt > average * 1.01] = 1.0
    state[mkt < average * 0.98] = 0.0
    state = state.ffill().fillna(0.0)

    # Fast brake for sudden market stress, which a 100-day average reacts to late.
    recent_vol = mkt.pct_change().rolling(10, min_periods=10).std() * np.sqrt(252)
    brake = pd.Series(1.0, index=index)
    brake[recent_vol > 0.28] = 0.25

    signal = weight * state * brake
    return signal.fillna(0.0).clip(0.0, 1.0)
