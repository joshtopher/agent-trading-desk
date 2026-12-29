import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: no claim that any stock trait predicts which names will win.
    # Exposure depends only on how tightly this symbol is currently tied to
    # the market, compared with its own past year.
    stock = bars["close"].pct_change()
    market = bars["mkt_close"].pct_change()

    # One-month correlation with SPY
    corr = stock.rolling(21, min_periods=21).corr(market)
    corr = corr.replace([np.inf, -np.inf], np.nan)

    # Where today's coupling sits within the trailing year (past data only)
    pct = corr.rolling(252, min_periods=126).rank(pct=True)
    pct = pct.rolling(5, min_periods=1).mean()

    # Full size up to the 55th percentile, flat from the 90th upward
    position = ((0.90 - pct) / 0.35).clip(0.0, 1.0)

    # Quarter steps, so small wobbles do not create trading costs
    position = (position * 4).round() / 4

    # Half size until there is enough history to judge coupling
    position = position.where(pct.notna(), 0.5)

    # The market itself has no coupling to measure (correlation is always 1)
    is_market = corr.rolling(63, min_periods=21).min() > 0.999
    position = position.mask(is_market, 1.0)

    return position.fillna(0.0).clip(0.0, 1.0)
