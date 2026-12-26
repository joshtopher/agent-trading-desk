"""Lottery-demand avoidance.

Dropped assumption from recent rejections: that a small, selective edge (a rare
entry, a calendar window, a narrow filter held in little size) earns enough after
costs. Here the default is to own the stock; the signal only removes exposure.

Premise: investors who want lottery-like payoffs bid up stocks after unusually
large up days, and those stocks then earn less per unit of risk.
"""

import numpy as np
import pandas as pd

WINDOW = 42   # days over which extreme moves are measured
TAIL = 5      # number of best / worst days averaged


def _best_days(x):
    return np.sort(x)[-TAIL:].mean()


def _worst_days(x):
    return np.sort(x)[:TAIL].mean()


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    ret = close.pct_change()

    best = ret.rolling(WINDOW).apply(_best_days, raw=True)
    worst = ret.rolling(WINDOW).apply(_worst_days, raw=True)

    # Upside tail compared with downside tail: above 1 means the spikes are upward.
    skew_ratio = best / (-worst).clip(lower=0.002)
    # Upside tail compared with what is normal for this same stock.
    normal_best = best.rolling(252, min_periods=84).median()
    spike_ratio = best / normal_best.clip(lower=0.002)

    not_skewed = ((1.45 - skew_ratio) / 0.45).clip(0.0, 1.0)
    not_spiking = ((1.70 - spike_ratio.fillna(1.0)) / 0.60).clip(0.0, 1.0)
    appetite = 0.2 + 0.8 * not_skewed * not_spiking

    # Fixed daily risk budget per name, so wild stocks get less money.
    vol = ret.rolling(63).std()
    size = (0.016 / vol.clip(lower=0.004)).clip(0.0, 1.0)

    # Market state: full size above the long average, a reduced core below it.
    mkt = bars["mkt_close"]
    mkt_avg = mkt.rolling(200, min_periods=100).mean()
    healthy = (mkt > mkt_avg * 0.99).astype(float)
    regime = 0.35 + 0.65 * healthy.rolling(5, min_periods=1).mean()

    target = (appetite * size * regime).rolling(5, min_periods=1).mean()

    # Coarse steps keep small wiggles from generating costly trades.
    target = (target * 5.0).round() / 5.0

    target = target.where(best.notna() & vol.notna(), 0.0)
    return target.fillna(0.0).clip(0.0, 1.0)
