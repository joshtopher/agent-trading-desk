import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    volume = bars["volume"].astype(float)
    market = bars["mkt_close"].astype(float)

    ret = close.pct_change()
    mret = market.pct_change()

    # Move beyond what the market explains; beta and noise use earlier days only.
    beta = (ret.rolling(120, min_periods=60).cov(mret)
            / mret.rolling(120, min_periods=60).var()).shift(1)
    resid = ret - beta * mret
    noise = resid.rolling(60, min_periods=40).std().shift(1)
    quiet_price = resid.abs() <= 1.25 * noise

    # Volume breakout or drought against the stock's own prior 49 sessions.
    prior = volume.shift(1).rolling(49, min_periods=40)
    high_line = prior.quantile(0.90)
    low_line = prior.quantile(0.10)

    # Monthly option expiry volume is mechanical and says nothing about visibility.
    dates = pd.DatetimeIndex(bars.index)
    expiry = pd.Series(
        (dates.weekday == 4) & (dates.day >= 15) & (dates.day <= 21),
        index=bars.index,
    )

    spike = ((volume > high_line) & quiet_price & ~expiry).astype(float)
    drought = (volume < low_line).astype(float)

    # The effect builds and lasts for about a month.
    spikes = spike.rolling(20, min_periods=1).sum()
    droughts = drought.rolling(20, min_periods=1).sum()
    lift = (spikes / 2.0).clip(0.0, 1.0)
    drag = ((droughts - 2.0) / 4.0).clip(0.0, 1.0)

    position = 0.55 + 0.45 * lift - 0.30 * drag

    # Market risk throttle.
    mvol = mret.rolling(20, min_periods=10).std() * np.sqrt(252.0)
    calm = (0.15 / mvol).clip(0.35, 1.0).fillna(1.0)
    long_avg = market.rolling(200, min_periods=100).mean()
    weak = market < long_avg
    throttle = calm * np.where(weak, 0.7, 1.0)

    target = (position * throttle).rolling(3, min_periods=1).mean()
    # Round to coarse steps so tiny changes do not create costly trades.
    target = (target * 10.0).round() / 10.0
    return target.fillna(0.0).clip(0.0, 1.0)
