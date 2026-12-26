import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Weight a stock by how recently its 12-month return turned positive.

    Every input is a trailing window, so day t uses only rows up to t.
    """
    close = bars["close"]

    # Smoothed 12-month log return, with a dead band to avoid flip-flopping.
    yearly = np.log(close / close.shift(252)).rolling(10).mean()
    state = pd.Series(np.nan, index=bars.index)
    state[yearly > 0.03] = 1.0
    state[yearly < -0.03] = 0.0
    state = state.ffill()

    # Each unbroken run of one state is an episode; age counts days inside it.
    episode = (state != state.shift(1)).cumsum()
    age = state.groupby(episode).cumcount()

    # Only an observed turn from down to up counts as a young trend. A stock
    # already rising when the data begins has an unknown age and gets no bonus.
    turned_up = ((state == 1.0) & (state.shift(1) == 0.0)).astype(float)
    observed_turn = turned_up.groupby(episode).cummax()
    freshness = np.exp(-age / 126.0) * observed_turn

    level = pd.Series(0.2, index=bars.index)          # no history yet
    level[state == 0.0] = 0.12                        # downtrend: small core
    level = level.where(state != 1.0, 0.4 + 0.6 * freshness)

    # Size down volatile stocks.
    vol = close.pct_change().rolling(63, min_periods=20).std() * np.sqrt(252)
    vol_scale = (0.25 / vol).clip(lower=0.3, upper=1.0).fillna(0.5)

    # Size down when the market is below its long average or turbulent.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    mkt_vol = mkt.pct_change().rolling(21, min_periods=10).std() * np.sqrt(252)
    trend_scale = pd.Series(1.0, index=bars.index).where(~(mkt < mkt_avg), 0.7)
    calm_scale = (0.20 / mkt_vol).clip(lower=0.5, upper=1.0).fillna(1.0)

    target = level * vol_scale * trend_scale * calm_scale

    # Trade in steps: move only when the target drifts far enough from the
    # current holding, which keeps turnover and costs low.
    held = np.zeros(len(target))
    current = 0.0
    for i, value in enumerate(target.fillna(0.0).to_numpy()):
        if abs(value - current) >= 0.08:
            current = value
        held[i] = current

    return pd.Series(held, index=bars.index).clip(0.0, 1.0)
