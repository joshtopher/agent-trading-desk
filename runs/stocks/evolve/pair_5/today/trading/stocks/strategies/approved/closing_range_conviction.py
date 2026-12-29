import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]

    # Close location in the day's range: -1 = closed on the low, +1 = on the high.
    spread = (high - low).where(high > low)
    location = ((2.0 * close - high - low) / spread).clip(-1.0, 1.0).fillna(0.0)

    # Two months of closes, judged against the stock's own past year.
    recent = location.rolling(42, min_periods=42).mean()
    usual = recent.rolling(252, min_periods=84).mean()
    scatter = recent.rolling(252, min_periods=84).std()
    z = (recent - usual) / scatter.where(scatter > 0)
    conviction = (0.6 + 0.5 * z).clip(0.0, 1.0)

    # Risk budget: smaller positions in wild stocks and in turbulent markets.
    stock_vol = close.pct_change().rolling(63, min_periods=42).std() * np.sqrt(252)
    market_vol = bars["mkt_close"].pct_change().rolling(21, min_periods=21).std() * np.sqrt(252)
    stock_size = (0.28 / stock_vol.where(stock_vol > 0)).clip(upper=1.0)
    market_size = ((0.14 / market_vol.where(market_vol > 0)) ** 2).clip(upper=1.0)

    raw = (conviction * stock_size * market_size).fillna(0.0)
    smooth = raw.ewm(span=5, adjust=False).mean()

    # Trade only when the target moves by a meaningful amount, to limit costs.
    values = smooth.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, target in enumerate(values):
        if target < 0.08:
            held = 0.0
        elif abs(target - held) >= 0.2:
            held = float(target)
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
