"""Split the money across the live strategies.

Each strategy's score is its recent Sharpe ratio (never below zero), divided by how much it
moves with the others, so two strategies that make the same bets don't count twice. Weights
follow the scores, and no strategy gets more than MAX_STRATEGY_WEIGHT; whatever the cap leaves
over stays in cash.

Every strategy that passed today's recheck keeps at least MIN_STRATEGY_WEIGHT, so strategies
that still clear the bar keep trading even after a weak few months.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from trading.engine import metrics

LOOKBACK_DAYS = 63  # about 3 months of trading days
MAX_STRATEGY_WEIGHT = 0.40
MIN_STRATEGY_WEIGHT = 0.10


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


def fill_weights(
    raw: dict[str, float], floors: dict[str, float] | None = None, cap: float = 1.0
) -> dict[str, float]:
    """Start every strategy at its floor, then hand out the rest in proportion to `raw`,
    never letting a weight go above `cap`. What can't be handed out stays unallocated."""
    floors = floors or {}
    weights = {k: min(floors.get(k, 0.0), cap) for k in raw}
    left = 1.0 - sum(weights.values())
    active = {k for k, v in raw.items() if v > 0 and weights[k] < cap}
    while left > 1e-12 and active:
        total = sum(raw[k] for k in active)
        give = {k: left * raw[k] / total for k in active}
        left = 0.0
        for k, amount in give.items():
            room = cap - weights[k]
            if amount >= room:
                weights[k] = cap
                left += amount - room
            else:
                weights[k] += amount
        active = {k for k in active if weights[k] < cap - 1e-12}
    return weights


def cap_weights(raw: dict[str, float], cap: float) -> dict[str, float]:
    """Weights in proportion to `raw`, each at most `cap`; the excess goes to the others."""
    return fill_weights(raw, None, cap)


def allocate(
    returns: dict[str, pd.Series],
    *,
    lookback: int = LOOKBACK_DAYS,
    max_weight: float = MAX_STRATEGY_WEIGHT,
    min_weight: float = MIN_STRATEGY_WEIGHT,
    min_for: set[str] | None = None,
) -> Allocation:
    """returns: {strategy: daily returns}. Only the last `lookback` days are used.

    min_for: the strategies that get at least `min_weight` (default: all of them). If there
    are too many for that, they share the money evenly.
    """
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

    eligible = set(names) if min_for is None else set(names) & set(min_for)
    floor = min(min_weight, 1.0 / len(eligible)) if eligible else 0.0
    weights = fill_weights(raw, {k: floor for k in eligible}, max_weight)
    details = {
        k: {
            "recent_sharpe": round(sharpes[k], 3),
            "overlap": round(overlap[k], 3),
            "weight": round(weights[k], 4),
        }
        for k in names
    }
    return Allocation(weights=weights, details=details)
