import numpy as np
import pandas as pd

# Shared assumption dropped from the rejected ideas: that a narrow entry window
# (a dip, a few days around month-end) earns enough while flat the rest of the time.
# Here a volatility-scaled position is always held; the calendar only tilts it.


def _period_start_close(close, key):
    # Last close of the previous period, known from the first day of the new one.
    new_period = key.ne(key.shift(1))
    return close.shift(1).where(new_period).ffill()


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    idx = pd.DatetimeIndex(bars.index)
    close = bars["close"].astype(float)
    mkt = bars["mkt_close"].astype(float)

    ret = close.pct_change()
    mkt_ret = mkt.pct_change()
    vol = ret.rolling(63, min_periods=20).std()
    rel_vol = (ret - mkt_ret).rolling(126, min_periods=40).std()

    year = pd.Series(idx.year, index=bars.index)
    quarter = pd.Series(idx.year * 10 + idx.quarter, index=bars.index)

    def relative_score(key):
        # Return since the period began, net of the market, in units of its usual noise.
        stock_move = np.log(close / _period_start_close(close, key))
        market_move = np.log(mkt / _period_start_close(mkt, key))
        elapsed = key.groupby(key).cumcount() + 1
        noise = rel_vol * np.sqrt(elapsed.clip(lower=15))
        return ((stock_move - market_move) / noise.replace(0.0, np.nan)).clip(-3, 3)

    q_score = relative_score(quarter)
    y_score = relative_score(year)

    def carried_from_last(score, key):
        new_period = key.ne(key.shift(1))
        return score.shift(1).where(new_period).ffill()

    last_q = carried_from_last(q_score, quarter)
    last_y = carried_from_last(y_score, year)

    # Calendar position uses only the date itself.
    month = np.asarray(idx.month)
    day = np.asarray(idx.day)
    q_first_month = ((month - 1) // 3) * 3 + 1
    q_last_month = q_first_month + 2
    month_in_q = month - q_first_month

    early = (month_in_q == 0) | ((month_in_q == 1) & (day <= 10))
    late = month == q_last_month
    january_side = early & (q_first_month == 1)
    q4_selling = (month == 11) | ((month == 12) & (day <= 18))
    q4_exhausted = (month == 12) & (day > 18)

    tilt = np.zeros(len(bars))
    # After a reporting date: the names pushed down recover, the dressed-up ones fade.
    tilt = np.where(early, -last_q.fillna(0.0).values, tilt)
    tilt = np.where(january_side, -last_y.fillna(0.0).values, tilt)
    # Before a reporting date: winners get bought, losers get dropped.
    tilt = np.where(late, q_score.fillna(0.0).values, tilt)
    # Tax-loss season works on the full-year result, then runs out of sellers.
    tilt = np.where(q4_selling, y_score.fillna(0.0).values, tilt)
    tilt = np.where(q4_exhausted, -y_score.fillna(0.0).values, tilt)

    tilt = pd.Series(tilt, index=bars.index)
    lean = 1.0 + 0.85 * np.tanh(tilt)

    stock_scale = (0.014 / vol).clip(upper=1.0)
    mkt_vol = mkt_ret.rolling(21, min_periods=10).std()
    market_scale = np.sqrt((0.010 / mkt_vol).clip(upper=1.0))

    target = 0.55 * stock_scale * market_scale * lean
    target = target.ewm(span=5, adjust=False).mean()
    target = (target * 20).round() / 20

    return target.fillna(0.0).clip(0.0, 1.0)
