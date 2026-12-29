"""capital_gains_overhang_hold: Holders sell winners too early (disposition effect), so stocks whose typical holder sits on a large paper gain are underpriced and drift up.
Estimate holders' cost basis from turnover-weighted past prices; review monthly and hold while the gain is large for the stock's risk."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    typical = (bars["high"] + bars["low"] + bars["close"]).astype(float) / 3.0
    volume = bars["volume"].astype(float).fillna(0.0)

    # Share of holders assumed to change hands each day: today's volume against
    # the past year's total (about one full turnover of the shares per year).
    year_volume = volume.rolling(252, min_periods=126).sum()
    turnover = (volume / year_volume.replace(0.0, np.nan)).clip(0.0, 0.25)

    # Turnover-weighted cost basis of current holders, built forward in time.
    prices = typical.to_numpy()
    shares = turnover.to_numpy()
    basis = np.full(len(bars), np.nan)
    current = np.nan
    for i in range(len(bars)):
        if np.isfinite(prices[i]):
            if np.isnan(current):
                current = prices[i]
            elif np.isfinite(shares[i]):
                current = (1.0 - shares[i]) * current + shares[i] * prices[i]
            else:
                # warm-up: plain running average until turnover is known
                current = current + (prices[i] - current) / min(i + 1, 126)
        basis[i] = current
    basis = pd.Series(basis, index=bars.index)

    # Paper gain of the typical holder, measured in units of the stock's own risk.
    overhang = 1.0 - basis / close
    annual_vol = close.pct_change().rolling(126, min_periods=126).std() * np.sqrt(252)
    score = overhang / annual_vol.replace(0.0, np.nan)

    # Review on the first session of each month, using data up to that close.
    month = pd.Series(bars.index.month, index=bars.index)
    review = (month != month.shift(1)).to_numpy()

    score_values = score.to_numpy()
    vol_values = annual_vol.to_numpy()
    position = np.zeros(len(bars))
    held = 0.0
    holding = False
    for i in range(len(bars)):
        if review[i] and i >= 252:
            s = score_values[i]
            v = vol_values[i]
            if np.isfinite(s) and np.isfinite(v) and v > 0:
                # enter on a clear gain, keep until it has mostly faded
                holding = s > (0.20 if holding else 0.35)
                held = min(1.0, 0.25 / v) if holding else 0.0
            else:
                holding = False
                held = 0.0
        position[i] = held

    return pd.Series(position, index=bars.index).clip(0.0, 1.0)
