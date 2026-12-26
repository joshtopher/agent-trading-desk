import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    flat = pd.Series(0.0, index=bars.index)
    buy_col = "sig_congress_buys_30d"
    sell_col = "sig_congress_sells_30d"
    if buy_col not in bars.columns or sell_col not in bars.columns:
        return flat

    buys = bars[buy_col].fillna(0.0)
    sells = bars[sell_col].fillna(0.0)

    # Net-buying state, carried for a month so one filing dropping out
    # of the 30-day window does not cause churn.
    backed = ((buys > 0) & (buys >= sells)).astype(float)
    held = backed.rolling(21, min_periods=1).max()

    # Heavy net selling ends the position early.
    dumped = (sells >= 3) & (sells > 2 * buys)
    held = held.where(~dumped, 0.0)

    # Smaller positions in volatile names, in quarter steps to limit turnover.
    returns = bars["close"].pct_change()
    vol = returns.rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.30 / vol).clip(upper=1.0)
    size = ((size * 4).round() / 4).fillna(0.5)

    # Market exposure: full above SPY's 150-day average, reduced below it.
    mkt = bars["mkt_close"]
    average = mkt.rolling(150, min_periods=40).mean()
    weak = mkt < average * 0.98
    strong = mkt > average
    state = pd.Series(np.nan, index=bars.index)
    state[strong] = 1.0
    state[weak] = 0.3
    gate = state.ffill().fillna(1.0)

    signal = held * size * gate
    return signal.fillna(0.0).clip(0.0, 1.0)
