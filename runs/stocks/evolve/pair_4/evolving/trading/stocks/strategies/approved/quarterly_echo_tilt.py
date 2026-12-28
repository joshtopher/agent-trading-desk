"""Quarterly echo: same-phase returns from earlier quarters tilt a broad holding.

Dropped assumption from the recent rejects: that a short-lived price or market
event (a dip, washout or pullback) pays enough after costs to carry the account.
Here the book stays broadly invested and the signal only tilts position size.
"""
import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]

    daily = close.pct_change()
    vol = daily.rolling(63, min_periods=20).std()

    # For each earlier quarter, take the 21 sessions that followed the date
    # one, two, three or four quarters ago. Every price used is at least
    # 42 sessions old, so nothing here looks ahead.
    echoes = []
    for lag in (63, 126, 189, 252):
        stock = close.shift(lag - 21) / close.shift(lag) - 1.0
        market = mkt.shift(lag - 21) / mkt.shift(lag) - 1.0
        echoes.append(stock - market)
    echo = pd.concat(echoes, axis=1).mean(axis=1)

    # Express in units of the stock's own 21-day noise. No history means neutral.
    noise = (vol * np.sqrt(21)).replace(0.0, np.nan)
    score = (echo / noise).clip(-1.0, 1.0).fillna(0.0)

    base = (0.5 + 0.8 * score).clip(0.0, 1.0)

    # Jumpy stocks get less capital.
    size = (0.018 / vol.replace(0.0, np.nan)).clip(0.35, 1.0).fillna(0.5)

    # Cut exposure in a falling market to limit the account drawdown.
    slow = mkt.rolling(200, min_periods=60).mean()
    gate = pd.Series(np.where(mkt < slow, 0.45, 1.0), index=bars.index)

    raw = base * size

    # Re-decide the stock position once a week and in coarse steps to save costs.
    stepped = (raw * 5.0).round() / 5.0
    weekly = stepped.where(bars.index.dayofweek == 4).ffill().fillna(0.0)

    return (weekly * gate).clip(0.0, 1.0)
