import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    idx = bars.index
    dates = pd.DatetimeIndex(idx)
    year = pd.Series(dates.year, index=idx)
    month = pd.Series(dates.month, index=idx)
    day = pd.Series(dates.day, index=idx)

    ret = np.log(close).diff()
    mret = np.log(mkt).diff()
    rel = ret - mret

    # Year-to-date return against the market, measured from last year's final close.
    # The base comes only from earlier rows.
    new_year = year.ne(year.shift(1))
    base_close = close.shift(1).where(new_year).ffill()
    base_mkt = mkt.shift(1).where(new_year).ffill()
    ytd_rel = np.log(close / base_close) - np.log(mkt / base_mkt)

    elapsed = year.groupby(year).cumcount() + 1
    rel_vol = rel.rolling(126, min_periods=60).std()
    scale = rel_vol * np.sqrt(elapsed.clip(lower=42))
    z = (ytd_rel / scale.replace(0.0, np.nan)).clip(-3.0, 3.0)

    # Last completed year's standing, used in January
    last_z = z.shift(1).where(new_year).ffill()

    z = z.fillna(0.0)
    last_z = last_z.fillna(0.0)
    lean = np.tanh(z)
    last_lean = np.tanh(last_z)

    # Spring and summer: mild continuation
    target = 0.70 + 0.20 * lean
    # Autumn: tax-loss selling weighs on the year's losers
    autumn = (month.isin([10, 11])) | ((month == 12) & (day <= 15))
    target = target.where(~autumn, 0.65 + 0.35 * lean)
    # Late December: selling pressure ends, losers recover
    late_dec = (month == 12) & (day > 15)
    target = target.where(~late_dec, 0.75 - 0.25 * lean)
    # January: rebound in last year's losers
    january = month == 1
    target = target.where(~january, 0.70 - 0.30 * last_lean)

    # Risk control: market turbulence, market trend, and the stock's own volatility
    mvol = mret.rolling(21, min_periods=15).std()
    mnorm = mvol.rolling(504, min_periods=126).median()
    calm = (mnorm / mvol).clip(upper=1.0).fillna(1.0)
    trend = mkt.rolling(200, min_periods=100).mean()
    weak = (mkt < trend)
    market_scale = calm * np.where(weak, 0.7, 1.0)

    svol = ret.rolling(63, min_periods=30).std()
    stock_scale = np.sqrt(0.018 / svol).clip(upper=1.0).fillna(0.8)

    raw = (target * market_scale * stock_scale).clip(0.0, 1.0).fillna(0.0)

    # Trade only on meaningful changes to keep costs low
    values = raw.to_numpy()
    out = np.zeros(len(values))
    held = 0.0
    for i, v in enumerate(values):
        if abs(v - held) >= 0.15 or (v < 0.05 and held > 0.0):
            held = v
        out[i] = held

    return pd.Series(out, index=idx).clip(0.0, 1.0)
