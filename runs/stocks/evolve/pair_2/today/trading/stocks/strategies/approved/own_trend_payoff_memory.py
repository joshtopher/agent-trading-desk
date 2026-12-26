import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: whether a stock's own past return predicts continuation or
    # reversal is a slow-moving trait of that stock. It is measured only from
    # outcomes already realised, then applied to today's trend readings.
    # Exposure is broad by default rather than gated on a narrow entry.
    close = bars["close"]
    ret = close.pct_change()

    views = []
    for horizon in (21, 63, 126, 252):
        past = close / close.shift(horizon) - 1.0
        state = np.sign(past).where(past.notna())

        # Yesterday's state against today's return: fully known today.
        # Correlation removes the stock's average drift, leaving timing only.
        held = state.shift(1)
        corr = held.rolling(756, min_periods=252).corr(ret)
        count = (held * ret).rolling(756, min_periods=252).count()
        corr = corr.replace([np.inf, -np.inf], np.nan)

        # Shrink weak evidence: full trust only near two standard errors.
        # Longer horizons overlap more, so this is a rough gauge, not a test.
        trust = (corr * np.sqrt(count) / 2.0).clip(-1.0, 1.0)

        views.append((trust * state).fillna(0.0))

    view = sum(views) / len(views)

    # Core holding, moved up or down by the learned view.
    tilt = (0.6 + 0.8 * view).clip(0.0, 1.0)

    # Size by risk so that volatile names and stressed periods carry less.
    vol = ret.rolling(63, min_periods=21).std() * np.sqrt(252)
    size = (0.22 / vol).clip(upper=1.0)

    # Trim in a weak market to contain drawdowns.
    mkt = bars["mkt_close"]
    weak = mkt < mkt.rolling(200, min_periods=100).mean()
    trim = pd.Series(np.where(weak, 0.5, 1.0), index=bars.index)

    target = (tilt * size * trim).fillna(0.0)

    # Smooth and step the position to keep turnover and costs low.
    smooth = target.ewm(span=10, adjust=False).mean()
    stepped = (smooth * 10).round() / 10

    return stepped.clip(0.0, 1.0).fillna(0.0)
