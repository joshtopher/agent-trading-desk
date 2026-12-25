"""Work out which paper orders would move the account to the approved strategies' targets."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from trading.core.kill_switch import kill_switch_on
from trading.stocks.risk import RiskLimits, daily_loss_hit

DEFAULT_LIMITS = RiskLimits()


@dataclass
class Order:
    symbol: str
    side: str  # "buy" or "sell"
    qty: float  # whole shares, or fractions of a share where the broker allows them
    est_value: float
    reason: str
    price: float = 0.0
    avg_cost: float = 0.0  # the account's average cost per share, for sells
    loss: bool = False  # a sell below the average cost
    closed_position: bool = False  # a sell of every share held


@dataclass
class OrderPlan:
    orders: list[Order] = field(default_factory=list)
    blocked: str = ""  # why no orders at all, if any
    notes: list[str] = field(default_factory=list)
    target_weights: dict[str, float] = field(default_factory=dict)
    # each strategy's slice of each target: {strategy: {symbol: weight}}
    strategy_targets: dict[str, dict[str, float]] = field(default_factory=dict)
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
            "strategy_targets": self.strategy_targets,
            "orders": [asdict(o) for o in self.orders],
        }

    @classmethod
    def from_dict(cls, d: dict) -> OrderPlan:
        return cls(
            orders=[Order(**o) for o in d.get("orders", [])],
            blocked=d.get("blocked", ""),
            notes=list(d.get("notes", [])),
            target_weights=dict(d.get("target_weights", {})),
            strategy_targets=dict(d.get("strategy_targets", {})),
            created=d.get("created", ""),
            account=dict(d.get("account", {})),
            synthetic=bool(d.get("synthetic", False)),
        )


def strategy_targets(
    signals: dict[str, dict[str, float]],
    strategy_weights: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Each strategy's own target weight per symbol, as a share of the whole account.

    A strategy splits its share of the money evenly across the stocks it wants today, scaled
    by its signal (0 to 1). So a strategy that wants 3 stocks puts a third of its money in
    each; one that wants nothing keeps its share in cash.
    """
    if strategy_weights is None:
        strategy_weights = {name: 1.0 / len(signals) for name in signals} if signals else {}
    out = {}
    for name, sig in signals.items():
        wanted = {sym: max(0.0, min(1.0, v)) for sym, v in sig.items() if v > 0}
        share = strategy_weights.get(name, 0.0)
        if not wanted or share <= 0:
            out[name] = {}
            continue
        out[name] = {sym: share * size / len(wanted) for sym, size in wanted.items()}
    return out


def capped_strategy_targets(
    signals: dict[str, dict[str, float]],
    symbols: list[str],
    limits: RiskLimits,
    strategy_weights: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """strategy_targets, with each symbol held to the position limit across all strategies.

    When several strategies together want more of a stock than the limit allows, each one's
    slice shrinks by the same factor, so the slices still add up to the stock's target.
    """
    per = strategy_targets(signals, strategy_weights)
    allowed = set(symbols)
    totals: dict[str, float] = {}
    for targets in per.values():
        for sym, w in targets.items():
            if sym in allowed:
                totals[sym] = totals.get(sym, 0.0) + w
    scale = {
        sym: (limits.max_position_pct / t if t > limits.max_position_pct else 1.0)
        for sym, t in totals.items()
    }
    return {
        name: {sym: w * scale[sym] for sym, w in targets.items() if sym in allowed}
        for name, targets in per.items()
    }


def target_weights(
    signals: dict[str, dict[str, float]],
    symbols: list[str],
    limits: RiskLimits,
    strategy_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Blend the strategies' latest signals into one target weight per symbol.

    signals: {strategy: {symbol: latest position 0..1}}
    strategy_weights: {strategy: share of the money}, from the sleeves. Without it every
    strategy gets an equal share. Each strategy splits its share evenly across the stocks it
    wants today (see strategy_targets), and every symbol is capped at the position limit.
    """
    weights = {s: 0.0 for s in symbols}
    if not signals or not symbols:
        return weights
    for targets in capped_strategy_targets(signals, symbols, limits, strategy_weights).values():
        for sym, w in targets.items():
            weights[sym] += w
    return {sym: min(w, limits.max_position_pct) for sym, w in weights.items()}


def _shares(value: float, price: float, fractional: bool) -> float:
    """Shares that value buys: down to 0.001 of a share if fractional, else whole shares."""
    if fractional:
        return math.floor(value / price * 1000) / 1000
    return float(math.floor(value / price))


def plan_orders(
    *,
    equity: float,
    last_equity: float,
    positions: dict[str, float],
    prices: dict[str, float],
    weights: dict[str, float],
    limits: RiskLimits = DEFAULT_LIMITS,
    root: Path = Path("."),
    avg_cost: dict[str, float] | None = None,
    wash_blocked: dict[str, str] | None = None,
    recent_buys: set[str] | None = None,
    fractionable: set[str] | None = None,
    waiting: set[str] | None = None,
) -> OrderPlan:
    """Return the orders that move current positions (in shares) to the target weights.

    Long only. Stocks in `fractionable` are bought in fractions of a share (to 0.001), so a
    pricey stock still gets its slice; others in whole shares. Sells come before buys so cash
    frees up first. The wash sale
    guard (see wash.py): no buys of a stock in `wash_blocked`, and a sale at a loss of a stock
    in `recent_buys` sells the whole position. A stock in `waiting` already has an order at the
    broker, so it gets no other until that one is done.
    """
    avg_cost = avg_cost or {}
    wash_blocked = wash_blocked or {}
    recent_buys = recent_buys or set()
    fractionable = fractionable or set()
    waiting = waiting or set()
    plan = OrderPlan(target_weights={s: round(w, 4) for s, w in weights.items()})
    if kill_switch_on(root):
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
        if sym in waiting:
            plan.notes.append(f"{sym}: skipped, an earlier order is still waiting")
            continue
        price = prices.get(sym)
        if not price or price <= 0:
            plan.notes.append(f"{sym}: no price, skipped")
            continue
        held = positions.get(sym, 0.0)
        target_value = weights.get(sym, 0.0) * equity
        target_qty = _shares(target_value, price, sym in fractionable)
        if held > 0 and sym not in weights:
            target_qty = 0.0
        delta = round(target_qty - held, 3)
        value = abs(delta) * price
        # A small strategy spread over many stocks needs small first buys, and a small position
        # must still be sellable. The higher minimum is for adjusting what's already held.
        opens_or_closes = held == 0 or target_qty == 0
        smallest = limits.min_open_close_value if opens_or_closes else limits.min_order_value
        if delta == 0 or value < smallest:
            continue
        if delta < 0:
            cost = float(avg_cost.get(sym, 0.0))
            loss = bool(cost) and price < cost
            qty = abs(delta)
            if target_qty == 0:
                qty = held  # sell every share, fractions included
            reason = f"down to {weights.get(sym, 0.0):.1%} of the account"
            if loss and sym in recent_buys and qty < held:
                qty = held
                reason = "selling all: a loss sale while recent buys are held (wash sale rule)"
            sells.append(
                Order(
                    sym,
                    "sell",
                    qty,
                    round(qty * price, 2),
                    reason,
                    price=round(price, 4),
                    avg_cost=round(cost, 4),
                    loss=loss,
                    closed_position=qty >= held,
                )
            )
        elif no_buys:
            continue
        elif sym in wash_blocked:
            plan.notes.append(
                f"{sym}: no buy until {wash_blocked[sym]}; it was sold at a loss (wash sale rule)"
            )
        else:
            buys.append(
                Order(
                    sym,
                    "buy",
                    delta,
                    round(value, 2),
                    f"up to {weights[sym]:.1%} of the account",
                    price=round(price, 4),
                )
            )
    plan.orders = sells + buys
    return plan
