import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Broad ownership scaled by the quality of the market's recent path.

    Dropped assumption: a selective stock-level entry or timing pattern earns
    enough after costs. Here the market state sets exposure for every stock.
    """
    close = bars["close"]
    mkt = bars["mkt_close"].ffill()
    mkt_ret = mkt.pct_change()

    # Share of the market's 3-month squared returns that came from down days.
    down_var = (mkt_ret.clip(upper=0.0) ** 2).rolling(63, min_periods=63).sum()
    all_var = (mkt_ret ** 2).rolling(63, min_periods=63).sum()
    down_share = down_var / all_var.replace(0.0, np.nan)
    balance = ((0.56 - down_share) / 0.12).clip(0.0, 1.0)

    # How close the market is to its 6-month high.
    drawdown = mkt / mkt.rolling(126, min_periods=63).max() - 1.0
    near_high = ((drawdown + 0.10) / 0.07).clip(0.0, 1.0)

    regime = (0.5 * balance + 0.5 * near_high).rolling(5, min_periods=5).mean()

    # Equalise risk across stocks.
    vol = close.pct_change().rolling(63, min_periods=63).std() * np.sqrt(252)
    size = (0.20 / vol.replace(0.0, np.nan)).clip(0.0, 1.0)

    # Halve stocks that are in their own long decline.
    long_avg = close.rolling(200, min_periods=100).mean()
    own = pd.Series(np.where(close > long_avg, 1.0, 0.5), index=bars.index)

    target = (regime * size * own).fillna(0.0).clip(0.0, 1.0)

    # Trade only on material changes to keep costs low.
    held = 0.0
    out = np.zeros(len(target))
    for i, value in enumerate(target.to_numpy()):
        if value < 0.08:
            held = 0.0
        elif abs(value - held) >= 0.15:
            held = float(value)
        out[i] = held

    return pd.Series(out, index=bars.index)
