import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise dropped: a selective, short-lived entry pattern pays after costs.
    # Here the book is held continuously and resized only on material changes.
    close = bars["close"]
    open_ = bars["open"]

    # Split each day's move into the session (open to close); overnight gaps are ignored.
    session = np.log(close / open_).replace([np.inf, -np.inf], np.nan)

    def session_score(window):
        total = session.rolling(window, min_periods=int(window * 0.8)).sum()
        noise = session.rolling(window, min_periods=int(window * 0.8)).std()
        return total / (noise * np.sqrt(window)).replace(0.0, np.nan)

    # Blend a half-year and a full-year view of session-hours demand.
    medium = session_score(126)
    slow = session_score(252).fillna(medium)
    score = (0.5 * medium + 0.5 * slow).rolling(10, min_periods=1).mean()

    # Partial position for a neutral score, full for clearly positive, none for clearly negative.
    strength = ((score + 0.4) / 1.4).clip(0.0, 1.0)

    # Volatility sizing on close-to-close risk, which includes the overnight gaps.
    vol = close.pct_change().rolling(63, min_periods=40).std() * np.sqrt(252)
    size = (0.22 / vol.replace(0.0, np.nan)).clip(0.0, 1.0)

    # Reduce exposure when the market is below its long average, with a 2% band.
    mkt = bars["mkt_close"]
    ratio = mkt / mkt.rolling(200, min_periods=120).mean()
    state = pd.Series(np.nan, index=bars.index)
    state[ratio > 1.01] = 1.0
    state[ratio < 0.99] = 0.3
    regime = state.ffill().fillna(0.6)

    raw = (strength * size * regime).fillna(0.0).clip(0.0, 1.0)

    # Trade only when the target moves materially, or when it goes to zero.
    out = np.zeros(len(raw))
    held = 0.0
    for i, target in enumerate(raw.to_numpy()):
        if target < 0.05:
            held = 0.0
        elif abs(target - held) >= 0.15:
            held = target
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
