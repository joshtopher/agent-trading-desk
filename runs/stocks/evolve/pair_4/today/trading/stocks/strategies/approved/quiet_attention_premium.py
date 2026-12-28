import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    index = bars.index

    def column(name):
        if name in bars.columns:
            return bars[name].astype(float)
        return pd.Series(np.nan, index=index)

    # Abnormal attention: last week's page views against the stock's own half year.
    views = np.log1p(column("sig_wiki_views"))
    recent = views.rolling(5, min_periods=3).mean()
    norm = views.rolling(126, min_periods=60).median()
    scale = (views - norm).abs().rolling(126, min_periods=60).median()
    surprise = ((recent - norm) / scale.clip(lower=0.05)).fillna(0.0)

    # Full size when attention is normal or low, down to 0.2 in a large surge.
    size = 1.0 - 0.8 * ((surprise - 0.5) / 2.5).clip(0.0, 1.0)

    # Attention arriving with a falling price is usually bad news still unfolding.
    falling = close < close.shift(5)
    size = size.where(~((surprise > 1.0) & falling), size * 0.6)

    # Small tilt from disclosed House trades (by filing date).
    net = column("sig_congress_buys_30d").fillna(0.0) - column("sig_congress_sells_30d").fillna(0.0)
    size = size + 0.15 * np.sign(net)

    # Market risk brake, so that drawdowns of the whole book stay limited.
    market = bars["mkt_close"]
    trend = market.rolling(150, min_periods=50).mean()
    market_vol = market.pct_change().rolling(21, min_periods=10).std() * np.sqrt(252)
    brake = pd.Series(1.0, index=index)
    brake = brake.where(~(market < trend), 0.6)
    brake = brake.where(~(market_vol > 0.22), brake * 0.55)

    target = (0.9 * size * brake).clip(0.0, 1.0).fillna(0.0)

    # Trade only on material changes, to keep costs low.
    held = 0.0
    out = np.zeros(len(target))
    for i, want in enumerate(target.to_numpy()):
        if abs(want - held) >= 0.2 or (want == 0.0 and held > 0.0):
            held = float(want)
        out[i] = held

    return pd.Series(out, index=index)
