import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    # Premise: not the LEVEL of risk, but how unpredictably it changes.
    # No dip entries and no price-direction signal for the individual stock.
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)

    # Range-based (Parkinson) daily variance, smoothed over one week.
    hl = np.log((high / low).where(high >= low))
    var = (hl ** 2) / (4.0 * np.log(2.0))
    week_var = var.rolling(5, min_periods=4).mean()

    # Log volatility, so the measure does not depend on how volatile the stock is.
    log_vol = 0.5 * np.log(week_var.where(week_var > 0))

    # Volatility of volatility over half a year, and over a year for stability.
    vov_half = log_vol.rolling(126, min_periods=80).std()
    vov_year = log_vol.rolling(252, min_periods=160).std()
    vov = 0.6 * vov_half + 0.4 * vov_year.fillna(vov_half)

    # Stable risk gets full weight, erratic risk gets a small one.
    tilt = (1.0 - (vov - 0.30) / 0.18 * 0.75).clip(0.25, 1.0)
    tilt = tilt.fillna(0.6)

    # Account-level protection: hold less when the whole market is turbulent
    # or in a long decline. This limits drawdowns; it is not the stock signal.
    mkt = bars["mkt_close"].astype(float).ffill()
    mret = mkt.pct_change()
    mvol = mret.rolling(21, min_periods=15).std() * np.sqrt(252.0)
    vol_scale = (0.16 / mvol).clip(0.35, 1.0).fillna(1.0)

    ma = mkt.rolling(200, min_periods=120).mean()
    trend_scale = pd.Series(1.0, index=bars.index)
    trend_scale[mkt < ma] = 0.7

    raw = (tilt * vol_scale * trend_scale).clip(0.0, 1.0).to_numpy()

    # Only move when the target has changed enough, to keep costs low.
    out = np.zeros(len(raw))
    held = 0.0
    for i, target in enumerate(raw):
        if np.isfinite(target) and abs(target - held) >= 0.12:
            held = round(float(target) * 20.0) / 20.0
        out[i] = held

    return pd.Series(out, index=bars.index).clip(0.0, 1.0)
