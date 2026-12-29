import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    market = bars["mkt_close"]

    # Relative strength line: the stock priced in units of SPY.
    rs = np.log(close / market)
    spread = rs.ewm(span=30, adjust=False).mean() - rs.ewm(span=130, adjust=False).mean()

    # Scale the trend gap by how noisy the relative line is, so one threshold fits all names.
    noise = rs.diff().rolling(100, min_periods=60).std() * np.sqrt(50)
    score = spread / noise.replace(0.0, np.nan)

    own_vol = close.pct_change().rolling(40, min_periods=30).std()
    size = (0.018 / own_vol.replace(0.0, np.nan)).clip(0.2, 1.0)

    # Outperforming a falling market by losing less is not enough: the stock must hold up itself.
    own_trend = close > close.rolling(100, min_periods=100).mean()
    market_up = market > market.rolling(200, min_periods=150).mean()

    out = np.zeros(len(bars))
    holding = False
    held_size = 0.0
    for i in range(len(bars)):
        s = score.iloc[i]
        z = size.iloc[i]
        if np.isnan(s) or np.isnan(z):
            holding = False
            held_size = 0.0
            continue

        if holding:
            if s < -0.1:
                holding = False
        elif s > 0.4 and own_trend.iloc[i]:
            holding = True
            held_size = z

        if not holding:
            held_size = 0.0
            continue

        # Resize only on large volatility changes to keep turnover low.
        if abs(z - held_size) > 0.25:
            held_size = z

        out[i] = held_size if market_up.iloc[i] else 0.4 * held_size

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
