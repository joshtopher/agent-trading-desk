import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Dropped assumption from the rejected ideas: that weakness, neglect or a rare
    # trigger pays. This holds persistent defensive strength for long stretches.
    close = bars["close"]
    mkt = bars["mkt_close"]
    ret = close.pct_change()
    mret = mkt.pct_change()

    # Average performance against SPY on days SPY fell, in units of own volatility.
    excess_on_down = (ret - mret).where(mret < 0)
    down_edge = excess_on_down.rolling(126, min_periods=40).mean()
    vol_long = ret.rolling(126, min_periods=80).std()
    resilience = down_edge / vol_long.replace(0.0, np.nan)

    # Resilience alone can be a stock that is quietly sinking, so require progress.
    rising = (close > close.rolling(150, min_periods=150).mean()) & (close > close.shift(126))

    # Wide bands between entry and exit keep turnover low.
    state = np.zeros(len(bars))
    held = False
    r_values = resilience.to_numpy()
    up_values = rising.to_numpy()
    sma_values = close.rolling(150, min_periods=150).mean().to_numpy()
    px = close.to_numpy()
    for i in range(len(bars)):
        r = r_values[i]
        if np.isnan(r) or np.isnan(sma_values[i]):
            held = False
        elif held:
            held = r > 0.03 and px[i] > 0.96 * sma_values[i]
        else:
            held = r > 0.11 and bool(up_values[i])
        state[i] = 1.0 if held else 0.0

    # Size down volatile names, in coarse steps to avoid constant small trades.
    vol_short = ret.rolling(42, min_periods=42).std() * np.sqrt(252)
    size = (0.25 / vol_short.replace(0.0, np.nan)).clip(upper=1.0)
    size = (size * 5).round() / 5

    # Carry less when the market itself is in a long downtrend.
    mkt_ok = mkt > mkt.rolling(200, min_periods=100).mean()
    regime = pd.Series(np.where(mkt_ok, 1.0, 0.5), index=bars.index)

    signal = pd.Series(state, index=bars.index) * size * regime
    return signal.fillna(0.0).clip(0.0, 1.0)
