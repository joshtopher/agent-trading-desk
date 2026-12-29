import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: stay invested by default. Attention is used as a risk forecast,
    # not as an entry trigger.
    idx = bars.index

    # 1. Abnormal attention: the past week's views against the stock's own
    #    half-year norm. Missing data is treated as normal attention.
    if "sig_wiki_views" in bars.columns:
        views = np.log1p(bars["sig_wiki_views"].astype(float).clip(lower=0))
        recent = views.rolling(5, min_periods=3).mean()
        normal = views.rolling(126, min_periods=40).median()
        spread = views.rolling(126, min_periods=40).quantile(0.75) - views.rolling(126, min_periods=40).quantile(0.25)
        # Surge in units of the stock's usual variation, with a floor so that
        # very steady pages do not react to tiny moves.
        surge = (recent - normal) / spread.clip(lower=0.15)
        attention = (1.0 - 0.45 * (surge - 0.5)).clip(0.15, 1.0)
        attention = attention.fillna(1.0)
    else:
        attention = pd.Series(1.0, index=idx)

    # 2. Market turbulence trim, to keep the account's drawdown contained.
    mkt_ret = bars["mkt_close"].pct_change()
    mkt_vol = mkt_ret.ewm(span=20, min_periods=10).std() * np.sqrt(252)
    market = (0.15 / mkt_vol).clip(0.35, 1.0).fillna(0.7)

    # 3. A slow, mild cap for structurally wild names.
    ret = bars["close"].pct_change()
    own_vol = ret.rolling(126, min_periods=40).std() * np.sqrt(252)
    cap = (0.35 / own_vol).clip(0.5, 1.0).fillna(0.7)

    raw = (attention * market * cap).clip(0.0, 1.0)

    # Trade only on material changes, to limit costs.
    out = np.zeros(len(raw))
    held = 0.0
    for i, target in enumerate(raw.to_numpy()):
        if np.isfinite(target) and abs(target - held) >= 0.2:
            held = round(target * 10) / 10
        out[i] = held
    return pd.Series(out, index=idx).clip(0.0, 1.0)
