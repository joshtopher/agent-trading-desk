import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Own stocks that have not recently behaved like lottery tickets.

    The premise is that demand for large, quick payoffs overprices names with
    big one-day jumps. Exposure is broad by default and no price direction
    forecast is made for the individual stock.
    """
    close = bars["close"]
    market = bars["mkt_close"]

    # Daily return beyond the market's, so market-wide rallies do not count.
    excess = close.pct_change() - market.pct_change()

    # Average of the five biggest market-beating days in the past quarter.
    jumps = excess.rolling(63, min_periods=63).apply(
        lambda x: np.sort(x)[-5:].mean(), raw=True
    )

    # Full size at 2.5% or less, nothing at 5% or more, linear between.
    weight = ((0.05 - jumps) / 0.025).clip(0.0, 1.0)

    # Portfolio-level risk control: half size while SPY is below its long average.
    long_avg = market.rolling(200, min_periods=100).mean()
    scale = pd.Series(np.where(market < long_avg, 0.5, 1.0), index=bars.index)

    # Smooth and step the size to avoid paying costs on small changes.
    target = (weight * scale).rolling(5, min_periods=1).mean()
    target = (target * 4).round() / 4

    return target.fillna(0.0).clip(0.0, 1.0)
