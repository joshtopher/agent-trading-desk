import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    none = pd.Series(0.0, index=bars.index)
    buys = bars.get("sig_congress_buys_30d", none).fillna(0.0)
    sells = bars.get("sig_congress_sells_30d", none).fillna(0.0)

    # Hold by default; step aside only on heavy net selling.
    dumped = (sells >= 3) & (sells > buys)
    held = (~dumped).astype(float)

    # Smaller positions in volatile names, in quarter steps to limit turnover.
    returns = bars["close"].pct_change()
    vol = returns.rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.30 / vol).clip(upper=1.0)
    size = ((size * 4).round() / 4).fillna(0.5)

    # Reduced exposure while SPY is below its 150-day average.
    mkt = bars["mkt_close"]
    average = mkt.rolling(150, min_periods=40).mean()
    gate = pd.Series(1.0, index=bars.index).where(~(mkt < average), 0.3)

    signal = held * size * gate
    return signal.fillna(0.0).clip(0.0, 1.0)
