import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: slow, firm-specific drift persists. No dip entries and no
    # short-term reversal; the stock is always at least partly held.
    stock = bars["close"].pct_change()
    market = bars["mkt_close"].pct_change()

    # Return not explained by the market, using a trailing one-year beta.
    beta = (stock.rolling(252, min_periods=126).cov(market)
            / market.rolling(252, min_periods=126).var())
    residual = stock - beta * market

    # Consistency of the residual over about 11 months, skipping the last one.
    past = residual.shift(21)
    window = past.rolling(231, min_periods=126)
    mean = window.mean()
    spread = window.std()
    score = mean / spread * np.sqrt(231)
    # The market itself has no residual; early rows have no history.
    score = score.where(spread > 1e-4, 0.0).fillna(0.0)

    tilt = 0.65 + 0.35 * (score / 1.5).clip(-1.0, 1.0)

    # Cut size only when market volatility is above its own usual level.
    mkt_vol = market.rolling(21, min_periods=15).std()
    usual_vol = mkt_vol.rolling(504, min_periods=126).median()
    throttle = (usual_vol / mkt_vol).clip(0.5, 1.0).fillna(1.0)

    target = (tilt * throttle).clip(0.0, 1.0)

    # Trade only on a meaningful change, to keep costs low.
    held = 0.0
    out = np.zeros(len(target))
    for i, value in enumerate(target.to_numpy()):
        if np.isfinite(value) and abs(value - held) >= 0.15:
            held = value
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
