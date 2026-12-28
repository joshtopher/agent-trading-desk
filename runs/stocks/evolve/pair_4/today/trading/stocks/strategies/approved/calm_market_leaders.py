import numpy as np
import pandas as pd


def _hysteresis(enter, leave):
    """1 after an entry condition, 0 after an exit condition, else unchanged."""
    state = pd.Series(np.nan, index=enter.index)
    state[enter] = 1.0
    state[leave] = 0.0
    return state.ffill().fillna(0.0)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    # Market regime: slow trend with a band to avoid whipsaws.
    mkt_ma = mkt.rolling(150, min_periods=100).mean()
    regime = _hysteresis(mkt > mkt_ma * 1.01, mkt < mkt_ma * 0.98)

    # Halve exposure when the market itself is turbulent.
    mkt_vol = mkt.pct_change().rolling(20).std() * np.sqrt(252)
    calm = pd.Series(1.0, index=bars.index).where(~(mkt_vol > 0.22), 0.5)

    # Leadership: medium-term cross-sectional rank, lightly smoothed.
    rank = bars["xs_rank_126"].rolling(5, min_periods=3).mean()
    stock_ma = close.rolling(100, min_periods=80).mean()
    leader = _hysteresis(
        (rank > 0.65) & (close > stock_ma),
        (rank < 0.45) | (close < stock_ma * 0.95),
    )

    # Volatility sizing, in coarse steps so small changes do not cause trades.
    vol = close.pct_change().rolling(60, min_periods=40).std() * np.sqrt(252)
    size = (0.30 / vol).clip(upper=1.0)
    size = (size * 4).round() / 4

    signal = leader * regime * calm * size
    return signal.replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(0.0, 1.0)
