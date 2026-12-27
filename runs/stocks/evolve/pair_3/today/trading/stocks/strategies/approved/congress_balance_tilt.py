import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Hold by default; size by the balance of House members' disclosed trades."""
    index = bars.index
    close = bars["close"]

    def column(name):
        if name in bars.columns:
            return bars[name].astype(float).fillna(0.0).clip(lower=0.0)
        return pd.Series(0.0, index=index)

    buys = column("sig_congress_buys_30d")
    sells = column("sig_congress_sells_30d")

    # Balance in (-1, 1). The +2 shrinks one-off filings toward neutral.
    balance = (buys - sells) / (buys + sells + 2.0)
    # Average over a quarter so the view outlasts the 30-day filing window.
    slow_balance = balance.rolling(63, min_periods=1).mean()
    lean = 0.5 * balance + 0.5 * slow_balance

    tilt = (0.55 + 1.1 * lean).clip(0.15, 1.0)

    # Risk scaling: wild names and wild periods get less capital.
    returns = close.pct_change()
    vol = returns.rolling(63, min_periods=20).std() * np.sqrt(252)
    risk_scale = (0.28 / vol).clip(0.35, 1.0).fillna(0.5)

    # Account-level protection in a slow market downtrend.
    market = bars["mkt_close"]
    market_avg = market.rolling(200, min_periods=100).mean()
    weak = (market < market_avg * 0.98)
    market_scale = pd.Series(np.where(weak, 0.55, 1.0), index=index)

    target = (tilt * risk_scale * market_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band: only move when the target has drifted meaningfully.
    values = target.to_numpy()
    held = np.zeros(len(values))
    position = 0.0
    for i, wanted in enumerate(values):
        if abs(wanted - position) >= 0.10:
            position = wanted
        held[i] = position

    return pd.Series(held, index=index).clip(0.0, 1.0)
