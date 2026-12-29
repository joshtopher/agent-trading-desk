import numpy as np
import pandas as pd


def _hysteresis(values, enter, leave, start):
    """Stateful on/off switch: on when enter is true, off when leave is true."""
    state = pd.Series(np.nan, index=values.index)
    state[enter] = 1.0
    state[leave] = 0.0
    return state.ffill().fillna(start)


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    index = bars.index

    if "sig_wiki_views" in bars.columns:
        views = bars["sig_wiki_views"].astype(float)
    else:
        views = pd.Series(np.nan, index=index)
    views = views.where(views > 0)

    # Each stock is compared only with its own past attention. Medians ignore
    # one-day news spikes, so only a lasting rise in interest counts.
    recent = views.rolling(21, min_periods=15).median()
    normal = views.rolling(252, min_periods=126).median()
    ratio = recent / normal

    quiet = _hysteresis(ratio, ratio < 1.05, ratio > 1.30, 1.0)

    # Without attention history there is no view either way: hold half size.
    stock_size = (0.25 + 0.75 * quiet).where(ratio.notna(), 0.5)

    # Slow market regime with a band, to limit drawdown without frequent trades.
    mkt = bars["mkt_close"].astype(float)
    trend = mkt / mkt.rolling(200, min_periods=100).mean()
    healthy = _hysteresis(trend, trend > 1.01, trend < 0.98, 1.0)
    market_size = 0.35 + 0.65 * healthy

    # Fixed size cut for stocks that are far wilder than usual equities, set in
    # coarse steps so that the position rarely changes.
    vol = bars["close"].pct_change().rolling(126, min_periods=40).std() * np.sqrt(252)
    wild = _hysteresis(vol, vol > 0.55, vol < 0.45, 0.0)
    vol_size = 1.0 - 0.4 * wild

    position = stock_size * market_size * vol_size
    return position.fillna(0.0).clip(0.0, 1.0)
