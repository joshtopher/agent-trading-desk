import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    """Buy intraday rejections of new short-term lows inside long-term uptrends."""
    high = bars["high"]
    low = bars["low"]
    close = bars["close"]
    mkt = bars["mkt_close"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = true_range.rolling(14).mean()

    # Long-term health of the stock and of the market.
    sma_long = close.rolling(200).mean()
    uptrend = (close > sma_long) & (sma_long > sma_long.shift(20))
    market_ok = mkt > mkt.rolling(200).mean()

    # Rejection bar: undercuts the prior 7-day low, then closes high in its range.
    day_range = (high - low).replace(0.0, np.nan)
    location = (close - low) / day_range
    new_low = low < low.shift(1).rolling(7).min()
    entry = new_low & (location > 0.6) & uptrend

    # Recovery target: close above the highest close of the previous 10 days.
    strength = close > close.shift(1).rolling(10).max()

    # Volatility sizing: the same rough risk budget for every name.
    vol = close.pct_change().rolling(20).std()
    size = (0.018 / vol).clip(upper=1.0).fillna(0.0)

    # Small core only in healthy stock and market conditions.
    core = 0.25 * size * (uptrend & market_ok).astype(float)

    entry_v = entry.to_numpy()
    strength_v = strength.to_numpy()
    close_v = close.to_numpy()
    low_v = low.to_numpy()
    atr_v = atr.to_numpy()
    size_v = size.to_numpy()
    core_v = core.to_numpy()
    market_v = market_ok.to_numpy()

    out = np.zeros(len(bars))
    in_trade = False
    stop = 0.0
    held = 0
    weight = 0.0

    for i in range(len(bars)):
        if in_trade:
            held += 1
            if close_v[i] < stop or strength_v[i] or held >= 15:
                in_trade = False
        elif entry_v[i] and not np.isnan(atr_v[i]):
            in_trade = True
            held = 0
            stop = low_v[i] - 1.0 * atr_v[i]
            # Half size when the whole market is below its long average.
            weight = size_v[i] * (1.0 if market_v[i] else 0.5)

        out[i] = max(weight, core_v[i]) if in_trade else core_v[i]

    # Coarse steps avoid paying costs for tiny daily size changes.
    out = np.round(out * 10.0) / 10.0
    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
