"""What each strategy holds right now. The broker only knows the account's total, so this book
says which strategy each position belongs to. Saved after every change, so a restart picks up
where it left off."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from trading.options.structures import CONTRACT, STRUCTURES, Contract

WASH_DAYS = 30


@dataclass
class Position:
    strategy: str
    symbol: str
    structure: str
    contracts: list[str]
    qty: int
    opened: str  # New York time
    paid: float  # cash paid per unit, fees left out; negative if it was paid up front
    needed: float  # cash one unit ties up
    value: float = 0.0  # what one unit would bring in if closed now

    @property
    def expiry(self) -> str:
        return Contract.parse(self.contracts[0]).expiry

    @property
    def profit(self) -> float:
        return (self.value - self.paid) * self.qty

    @property
    def set_aside(self) -> float:
        """Cash held back for it, beyond what was paid."""
        if self.paid > 0:
            return 0.0
        return self.needed * self.qty


@dataclass
class Book:
    path: Path
    positions: list[Position] = field(default_factory=list)
    blocked: dict[str, str] = field(default_factory=dict)  # stock -> day it can be traded again
    realized: dict[str, float] = field(default_factory=dict)  # strategy -> closed profit

    @classmethod
    def load(cls, path: Path) -> Book:
        if not path.exists():
            return cls(path)
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            path, [Position(**p) for p in d["positions"]], d["blocked"], d.get("realized", {})
        )

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "positions": [asdict(p) for p in self.positions],
            "blocked": self.blocked,
            "realized": self.realized,
        }
        new = self.path.with_suffix(".new")
        new.write_text(json.dumps(data, indent=1), encoding="utf-8")
        new.replace(self.path)

    def held(self, strategy: str, symbol: str) -> Position | None:
        return next(
            (p for p in self.positions if (p.strategy, p.symbol) == (strategy, symbol)), None
        )

    def free_cash(self, strategy: str, money: float) -> float:
        """What this strategy can still spend out of its money."""
        used = sum(
            max(p.paid * p.qty, 0.0) + p.set_aside for p in self.positions if p.strategy == strategy
        )
        return money - used

    def is_blocked(self, symbol: str, today: str) -> bool:
        return today < self.blocked.get(symbol, "")

    def close(self, p: Position, received: float, now: datetime) -> float:
        """Take a position off the book. Returns its profit. A loss blocks the stock for 30
        days for every strategy, since the wash sale rule looks at the whole account."""
        profit = (received - p.paid) * p.qty
        self.positions.remove(p)
        self.realized[p.strategy] = self.realized.get(p.strategy, 0.0) + profit
        if profit < 0:
            self.blocked[p.symbol] = (now.date() + timedelta(days=WASH_DAYS)).isoformat()
        return profit


def unit_cost(structure: str, prices: list[float], stock: float) -> float:
    """Cash for one unit at these option prices: paid to open, or received to close."""
    s = STRUCTURES[structure]
    options = sum(leg.side * p for leg, p in zip(s.legs, prices, strict=True)) * CONTRACT
    return options + s.shares * stock
