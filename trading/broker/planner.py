"""Work out which paper orders would move the account to the approved strategies' targets."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from trading.broker.risk import RiskLimits, daily_loss_hit, kill_switch_on

DEFAULT_LIMITS = RiskLimits()


@dataclass
class Order:
    symbol: str
    side: str  # "buy" or "sell"
    qty: int
    est_value: float
    reason: str


@dataclass
class OrderPlan:
    orders: list[Order] = field(default_factory=list)
    blocked: str = ""  # why no orders at all, if any
    notes: list[str] = field(default_factory=list)
    target_weights: dict[str, float] = field(default_factory=dict)
    created: str = ""  # when the plan was made, UTC ISO time; also the plan's id
    account: dict = field(default_factory=dict)  # equity and positions the plan was made from
    synthetic: bool = False  # made from made-up data: never sent

    def as_dict(self) -> dict:
        return {
            "created": self.created,
            "synthetic": self.synthetic,
            "account": self.account,
            "blocked": self.blocked,
            "notes": self.notes,
            "target_weights": self.target_weights,
            "orders": [asdict(o) for o in self.orders],
        }

    @classmethod
    def from_dict(cls, d: dict) -> OrderPlan:
        return cls(
            orders=[Order(**o) for o in d.get("orders", [])],
            blocked=d.get("blocked", ""),
            notes=list(d.get("notes", [])),
            target_weights=dict(d.get("target_weights", {})),
            created=d.get("created", ""),
            account=dict(d.get("account", {})),
            synthetic=bool(d.get("synthetic", False)),
        )


def target_weights(
    signals: dict[str, dict[str, float]],
    symbols: list[str],
    limits: RiskLimits,
    strategy_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Blend the strategies' latest signals into one target weight per symbol.

    signals: {strategy: {symbol: latest position 0..1}}
    strategy_weights: {strategy: share of the money}, from the allocator. Without it every
    strategy gets an equal share. Each symbol gets an equal slice of a strategy's share, and
    every symbol is capped at the position limit.
    """
    if not signals or not symbols:
        return {s: 0.0 for s in symbols}
    if strategy_weights is None:
        strategy_weights = {name: 1.0 / len(signals) for name in signals}
    share = 1.0 / len(symbols)
    weights = {}
    for sym in symbols:
        total = sum(
            strategy_weights.get(name, 0.0) * max(0.0, min(1.0, sig.get(sym, 0.0)))
            for name, sig in signals.items()
        )
        weights[sym] = min(total * share, limits.max_position_pct)
    return weights


def plan_orders(
    *,
    equity: float,
    last_equity: float,
    positions: dict[str, float],
    prices: dict[str, float],
    weights: dict[str, float],
    limits: RiskLimits = DEFAULT_LIMITS,
    root: Path = Path("."),
) -> OrderPlan:
    """Return the orders that move current positions (in shares) to the target weights.

    Long only, whole shares. Sells come before buys so cash frees up first.
    """
    plan = OrderPlan(target_weights={s: round(w, 4) for s, w in weights.items()})
    if kill_switch_on(limits, root):
        plan.blocked = "kill switch is on"
        return plan
    no_buys = daily_loss_hit(equity, last_equity, limits)
    if no_buys:
        plan.notes.append(
            f"daily loss stop: account is down {1 - equity / last_equity:.1%} since the last "
            "close, so only sells are planned"
        )

    sells, buys = [], []
    for sym in sorted(set(weights) | set(positions)):
        price = prices.get(sym)
        if not price or price <= 0:
            plan.notes.append(f"{sym}: no price, skipped")
            continue
        held = positions.get(sym, 0.0)
        target_value = weights.get(sym, 0.0) * equity
        target_qty = math.floor(target_value / price)
        if held > 0 and sym not in weights:
            target_qty = 0
        delta = target_qty - held
        value = abs(delta) * price
        if delta == 0 or value < limits.min_order_value:
            continue
        if delta < 0:
            sells.append(
                Order(
                    sym,
                    "sell",
                    int(abs(delta)),
                    round(value, 2),
                    f"down to {weights.get(sym, 0.0):.1%} of the account",
                )
            )
        elif no_buys:
            continue
        else:
            buys.append(
                Order(
                    sym,
                    "buy",
                    int(delta),
                    round(value, 2),
                    f"up to {weights[sym]:.1%} of the account",
                )
            )
    plan.orders = sells + buys
    return plan
