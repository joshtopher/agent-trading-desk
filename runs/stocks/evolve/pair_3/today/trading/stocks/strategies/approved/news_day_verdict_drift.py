import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    volume = bars["volume"].astype(float)
    ret = close.pct_change()
    mkt = bars["mkt_close"].pct_change()

    # Stock-specific move: remove the market, using a beta known the day before.
    beta = ret.rolling(126, min_periods=40).cov(mkt) / mkt.rolling(126, min_periods=40).var()
    beta = beta.shift(1).clip(0.0, 3.0).fillna(1.0)
    resid = ret - beta * mkt
    resid_sd = resid.rolling(126, min_periods=40).std().shift(1)
    z = (resid / resid_sd.where(resid_sd > 1e-6)).clip(-5.0, 5.0)

    usual_volume = volume.rolling(63, min_periods=20).median().shift(1)
    rel_volume = volume / usual_volume.where(usual_volume > 0)

    # A news day: both an unusual stock-specific move and unusual volume.
    news = ((z.abs() > 2.0) & (rel_volume > 1.7)).astype(float)
    verdict = z.where(news > 0, 0.0).fillna(0.0)

    # Fading average of the verdicts, shrunk toward zero when there are few.
    total = verdict.ewm(halflife=63, adjust=False).mean()
    count = news.ewm(halflife=63, adjust=False).mean()
    score = total / (count + 0.01)

    lean = 0.60 + 0.35 * np.tanh(score / 1.5)

    vol = ret.rolling(63, min_periods=20).std()
    risk_scale = (0.018 / vol.where(vol > 0)).clip(0.35, 1.0).fillna(0.5)

    market = bars["mkt_close"]
    weak = market < market.rolling(200, min_periods=100).mean()
    market_scale = pd.Series(np.where(weak, 0.7, 1.0), index=bars.index)

    target = (lean * risk_scale * market_scale).clip(0.0, 1.0).fillna(0.0)

    # No-trade band to keep costs down.
    values = target.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, want in enumerate(values):
        if abs(want - held) >= 0.10:
            held = want
        out[i] = held

    return pd.Series(out, index=bars.index)
