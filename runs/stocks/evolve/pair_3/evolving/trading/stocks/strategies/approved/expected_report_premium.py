import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: a predictable company calendar (inferred from volume), not price timing.
    # The last rejected ideas relied on selective price entries with idle cash in between,
    # so this one always keeps a core position.
    close = bars["close"]
    ret = close.pct_change()
    gap = bars["open"] / close.shift(1) - 1.0

    # Report-like day: heavy volume plus an unusual overnight gap, on a calm market day.
    # Baselines are shifted so a day is compared only with the days before it.
    usual_volume = bars["volume"].rolling(63, min_periods=40).median().shift(1)
    usual_move = ret.rolling(63, min_periods=40).std().shift(1)
    market_calm = bars["mkt_close"].pct_change().abs() < 0.025
    event = (
        (bars["volume"] > 1.8 * usual_volume)
        & (gap.abs() > 1.2 * usual_move)
        & market_calm
    ).astype(float)

    # For each of the last four quarters: was there an event about 63*k days before
    # some day in the coming two weeks? All lags are positive (past rows only).
    hits = pd.Series(0.0, index=bars.index)
    for k in range(1, 5):
        seen = pd.Series(0.0, index=bars.index)
        for lag in range(63 * k - 10, 63 * k + 3):
            seen = np.maximum(seen, event.shift(lag).fillna(0.0))
        hits = hits + seen

    # A repeating pattern (2+ of 4 quarters) marks a report as due.
    due = ((hits - 1.0) / 2.0).clip(lower=0.0, upper=1.0)

    # Once a fresh report has landed, the wait is over: drop back to the core.
    just_reported = event.rolling(15, min_periods=1).max()
    due = due.where(just_reported < 0.5, 0.0)

    exposure = 0.4 + 0.6 * due

    # Risk control: smaller in volatile names and when the market is below trend.
    vol = ret.rolling(63, min_periods=20).std() * np.sqrt(252)
    size = (0.25 / vol).clip(upper=1.0)
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    market_mult = pd.Series(np.where(mkt < 0.98 * mkt_avg, 0.55, 1.0), index=bars.index)

    position = exposure * size * market_mult
    # Coarse steps avoid paying costs for tiny resizes.
    position = (position * 10).round() / 10
    return position.fillna(0.0).clip(0.0, 1.0)
