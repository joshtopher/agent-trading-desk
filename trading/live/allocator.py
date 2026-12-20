"""Split the money across the live strategies.

Each strategy's score is its recent Sharpe ratio (never below zero), divided by how much it
moves with the others, so two strategies that make the same bets don't count twice. Weights
follow the scores, and no strategy gets more than MAX_STRATEGY_WEIGHT; whatever the cap leaves
over stays in cash.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from trading.engine import metrics

LOOKBACK_DAYS = 63  # about 3 months of trading days
MAX_STRATEGY_WEIGHT = 0.40


@dataclass
class Allocation:
    weights: dict[str, float] = field(default_factory=dict)
    details: dict[str, dict] = field(default_factory=dict)

    @property
    def cash(self) -> float:
        return max(0.0, 1.0 - sum(self.weights.values()))

    def as_dict(self) -> dict:
        return {
            "weights": {k: round(v, 4) for k, v in self.weights.items()},
            "cash": round(self.cash, 4),
            "details": self.details,
        }


def cap_weights(raw: dict[str, float], cap: float) -> dict[str, float]:
    """Normalise `raw` to sum to 1, then cap each weight and hand the excess to the uncapped
    ones in proportion. If every weight hits the cap, the rest stays unallocated."""
    total = sum(raw.values())
    if total <= 0:
        return {k: 0.0 for k in raw}
    weights = {k: v / total for k, v in raw.items()}
    capped: set[str] = set()
    while True:
        over = [k for k, w in weights.items() if w > cap + 1e-12]
        if not over:
            return weights
        for k in over:
            capped.add(k)
            weights[k] = cap
        free = [k for k in weights if k not in capped and weights[k] > 0]
        left = 1.0 - cap * len(capped)
        free_total = sum(raw[k] for k in free)
        if not free or free_total <= 0 or left <= 0:
            return weights
        for k in free:
            weights[k] = left * raw[k] / free_total


def allocate(
    returns: dict[str, pd.Series],
    *,
    lookback: int = LOOKBACK_DAYS,
    max_weight: float = MAX_STRATEGY_WEIGHT,
) -> Allocation:
    """returns: {strategy: daily returns}. Only the last `lookback` days are used."""
    if not returns:
        return Allocation()
    recent = pd.DataFrame(returns).iloc[-lookback:].fillna(0.0)
    names = list(recent.columns)
    sharpes = {k: metrics.sharpe(recent[k]) for k in names}
    scores = {k: max(0.0, s) for k, s in sharpes.items()}
    if not any(scores.values()):
        scores = {k: 1.0 for k in names}  # nobody is winning lately: split evenly

    corr = recent.corr().fillna(0.0).clip(lower=0.0)
    overlap = {}
    for k in names:
        others = [corr.loc[k, j] for j in names if j != k]
        overlap[k] = float(sum(others) / len(others)) if others else 0.0
    raw = {k: scores[k] / (1.0 + overlap[k]) for k in names}

    weights = cap_weights(raw, max_weight)
    details = {
        k: {
            "recent_sharpe": round(sharpes[k], 3),
            "overlap": round(overlap[k], 3),
            "weight": round(weights[k], 4),
        }
        for k in names
    }
    return Allocation(weights=weights, details=details)
