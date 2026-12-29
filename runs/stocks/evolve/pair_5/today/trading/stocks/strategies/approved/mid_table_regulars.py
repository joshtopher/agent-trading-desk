import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    rank = bars["xs_rank_21"]

    # 1 when the stock sat at either end of the peer table that day, else 0.
    # Days without a ranking stay missing so they don't count as "mid-table".
    extreme = ((rank > 0.85) | (rank < 0.15)).astype(float).where(rank.notna())

    # Share of the past half year spent at an extreme (about 0.30 is typical).
    share = extreme.rolling(126, min_periods=63).mean()

    # Never extreme enough -> fully long; often extreme -> flat.
    weight = ((0.45 - share) / 0.35).clip(0.0, 1.0)

    # Smooth and use coarse steps to keep turnover and costs low.
    weight = weight.rolling(10, min_periods=1).mean()
    weight = (weight * 10).round() / 10

    return weight.fillna(0.0).clip(0.0, 1.0)
