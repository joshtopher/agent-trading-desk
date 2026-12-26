import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # The last three rejections relied on a narrow entry or a single static trait
    # paying enough on its own. Here exposure is broad and only its size is tilted.
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()
    mret = mkt.pct_change()

    # Market state known at each close: trend (up/down) x volatility (calm/rough).
    trend_up = mkt > mkt.rolling(100, min_periods=20).mean()
    mvol = mret.rolling(20, min_periods=10).std()
    calm = mvol <= mvol.rolling(252, min_periods=40).median()
    state = trend_up.astype(int) * 2 + calm.astype(int)

    # Return versus the market on day t belongs to the state seen at t-1.
    excess = (ret - mret).clip(-0.10, 0.10)
    prior_state = state.shift(1)

    # For today's state, how strongly did this stock beat the market before?
    score = pd.Series(0.0, index=bars.index)
    for s in range(4):
        x = excess.where(prior_state == s)
        total = x.fillna(0.0).rolling(1260, min_periods=1).sum()
        squares = (x ** 2).fillna(0.0).rolling(1260, min_periods=1).sum()
        count = x.notna().astype(float).rolling(1260, min_periods=1).sum()
        std = np.sqrt(squares / count.where(count > 20))
        # Shrunk t-statistic: thin histories count for little.
        t_stat = total / (std.where(std > 1e-6) * np.sqrt(count + 120.0))
        score = score.where(state != s, t_stat.fillna(0.0))

    score = score.rolling(5, min_periods=1).mean()
    tilt = 0.55 + 0.45 * np.tanh(1.5 * score)

    # Size by the stock's own risk, and trim when the whole market is stressed.
    vol = ret.rolling(60, min_periods=20).std() * np.sqrt(252)
    size = (0.20 / vol).clip(upper=1.0)
    stress = pd.Series(1.0, index=bars.index)
    stress = stress.where(trend_up | calm, 0.6)

    raw = (size * tilt * stress).fillna(0.0).clip(0.0, 1.0)

    # Only move when the target differs enough, to keep trading costs low.
    held = 0.0
    out = np.zeros(len(raw))
    for i, target in enumerate(raw.to_numpy()):
        if abs(target - held) > 0.08 or target == 0.0:
            held = target
        out[i] = held
    return pd.Series(out, index=bars.index)
