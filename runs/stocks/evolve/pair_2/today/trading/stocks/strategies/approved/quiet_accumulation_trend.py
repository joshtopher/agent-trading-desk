import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    high = bars["high"]
    low = bars["low"]
    close = bars["close"]
    volume = bars["volume"].fillna(0.0)

    # Where the close sits in the day's range: -1 at the low, +1 at the high.
    day_range = (high - low).replace(0.0, np.nan)
    location = ((2.0 * close - high - low) / day_range).fillna(0.0).clip(-1.0, 1.0)

    window = 42
    total_volume = volume.rolling(window).sum().replace(0.0, np.nan)
    money_flow = (location * volume).rolling(window).sum() / total_volume

    # Share of recent volume that traded on up days.
    up_day = (close > close.shift(1)).astype(float)
    up_share = (up_day * volume).rolling(window).sum() / total_volume

    trend = close.rolling(100).mean()
    daily_vol = close.pct_change().rolling(40).std()

    market = bars["mkt_close"]
    market_average = market.rolling(200, min_periods=120).mean()

    n = len(bars)
    position = np.zeros(n)
    market_ok = False
    holding = False
    size = 0.0

    flow = money_flow.to_numpy()
    share = up_share.to_numpy()
    price = close.to_numpy()
    avg = trend.to_numpy()
    vol = daily_vol.to_numpy()
    mkt = market.to_numpy()
    mkt_avg = market_average.to_numpy()

    for i in range(n):
        # Market regime with a small band to avoid flip-flopping.
        if not np.isnan(mkt_avg[i]):
            if mkt[i] > mkt_avg[i] * 1.01:
                market_ok = True
            elif mkt[i] < mkt_avg[i] * 0.98:
                market_ok = False

        if np.isnan(flow[i]) or np.isnan(share[i]) or np.isnan(avg[i]) or np.isnan(vol[i]):
            continue

        if holding:
            distribution = flow[i] < -0.02 and share[i] < 0.52
            broken = price[i] < avg[i] * 0.96
            if distribution or broken or not market_ok:
                holding = False
        elif market_ok and price[i] > avg[i] and flow[i] > 0.07 and share[i] > 0.53:
            holding = True
            # Size is fixed at entry so that costs are not spent on small resizing.
            size = float(min(1.0, 0.017 / max(vol[i], 1e-6)))

        position[i] = size if holding else 0.0

    return pd.Series(position, index=bars.index)
