"""Sleeves: each live strategy owns a slice of the money that grows or shrinks with its own
results only, so a winner compounds and a loser only loses its own money.

The ledger is kept in runs/<desk>/sleeves.json, in dollars:

- Each run marks every sleeve to market with its strategy's own-signal daily returns (fees and
  slippage included) for the trading days since the last run.
- The whole ledger is then scaled to the paper account's real value, so it never drifts from
  what Alpaca reports. This keeps every sleeve's share; it only fixes the dollar level.
- A strategy that leaves the roster (benched or retired) has its sleeve closed into the reserve.
- A new strategy gets a starting sleeve of 1/ROSTER_CAP of the money (12.5% with 8 slots). Once
  the roster has been full, a newcomer is on probation and starts at PROBATION_SLEEVE (3%); when
  probation ends it's topped up to a full starting sleeve from the reserve.
- No sleeve may be worth more than MAX_SLEEVE (40%) of the money. The excess goes to the reserve.

The reserve is cash. It keeps only what's already spoken for: one starting sleeve for each
empty roster slot, and the top-up each strategy on probation will get when probation ends.
Anything above that is split equally among the full-share sleeves under the cap, so spare cash
doesn't sit idle.

Each strategy's share of the money is its sleeve divided by all sleeves plus the reserve. The
order planner turns those shares into orders, under the same risk limits and kill switch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

MAX_SLEEVE = 0.40
PROBATION_SLEEVE = 0.03


@dataclass
class Ledger:
    sleeves: dict[str, dict] = field(default_factory=dict)
    reserve: float = 0.0
    updated: str = ""

    @property
    def total(self) -> float:
        return self.reserve + sum(s["dollars"] for s in self.sleeves.values())

    def shares(self) -> dict[str, float]:
        total = self.total
        if total <= 0:
            return {k: 0.0 for k in self.sleeves}
        return {k: s["dollars"] / total for k, s in self.sleeves.items()}

    def as_dict(self) -> dict:
        return {
            "updated": self.updated,
            "total": round(self.total, 2),
            "reserve": round(self.reserve, 2),
            "sleeves": {
                k: {**v, "dollars": round(v["dollars"], 2), "invested": round(v["invested"], 2)}
                for k, v in sorted(self.sleeves.items())
            },
        }


def load(path: Path, starting_equity: float) -> Ledger:
    """Read the ledger, or start one where all the money is in the reserve."""
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        return Ledger(d["sleeves"], d["reserve"], d.get("updated", ""))
    return Ledger(reserve=float(starting_equity))


def save(ledger: Ledger, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger.as_dict(), indent=1) + "\n", encoding="utf-8")


def mark_to_market(ledger: Ledger, returns: dict[str, pd.Series], last_bar: pd.Timestamp) -> None:
    """Grow each sleeve by its strategy's daily returns since it was last marked.

    returns[name] at date d is the return earned from d's close to the next close, so the
    newest bar's value isn't known yet and is never applied.
    """
    for name, sleeve in ledger.sleeves.items():
        r = returns.get(name)
        if r is None:
            continue
        applied = pd.Timestamp(sleeve["applied_through"])
        new = r[(r.index > applied) & (r.index < last_bar)]
        if len(new):
            sleeve["dollars"] *= float((1 + new).prod())
            sleeve["applied_through"] = new.index[-1].strftime("%Y-%m-%d")


def rescale(ledger: Ledger, equity: float) -> None:
    """Scale every sleeve and the reserve so the ledger adds up to the account's value."""
    total = ledger.total
    if total <= 0 or equity <= 0:
        return
    factor = equity / total
    ledger.reserve *= factor
    for s in ledger.sleeves.values():
        s["dollars"] *= factor
        s["invested"] *= factor


def _move(ledger: Ledger, name: str, amount: float) -> None:
    """Move money from the reserve into a sleeve (negative: back to the reserve)."""
    ledger.reserve -= amount
    ledger.sleeves[name]["dollars"] += amount
    ledger.sleeves[name]["invested"] += amount


def reconcile(
    ledger: Ledger,
    live: list[str],
    probation: dict[str, str],
    *,
    cap: int,
    today: str,
    applied_through: str,
    max_sleeve: float = MAX_SLEEVE,
    probation_sleeve: float = PROBATION_SLEEVE,
) -> list[str]:
    """Close, open, top up, cap and refill sleeves. Returns what happened, in words."""
    events = []
    total = ledger.total
    start = total / cap if cap else 0.0

    for name in [n for n in ledger.sleeves if n not in live]:
        ledger.reserve += ledger.sleeves.pop(name)["dollars"]
        events.append(f"closed {name}'s sleeve into the reserve")

    for name in live:
        if name in ledger.sleeves:
            continue
        on_probation = name in probation
        size = min(probation_sleeve * total if on_probation else start, max(ledger.reserve, 0.0))
        ledger.sleeves[name] = {
            "dollars": 0.0,
            "invested": 0.0,
            "opened": today,
            "applied_through": applied_through,
            "probation": on_probation,
        }
        _move(ledger, name, size)
        events.append(f"opened {name} with ${size:,.0f}" + (" (probation)" if on_probation else ""))

    for name, s in ledger.sleeves.items():
        if s.get("probation") and name not in probation:
            s["probation"] = False
            top_up = min(max(start - s["dollars"], 0.0), max(ledger.reserve, 0.0))
            if top_up > 0:
                _move(ledger, name, top_up)
                events.append(f"{name} finished probation: topped up by ${top_up:,.0f}")

    for name, s in ledger.sleeves.items():
        excess = s["dollars"] - max_sleeve * total
        if excess > 0:
            _move(ledger, name, -excess)
            events.append(f"{name} hit the {max_sleeve:.0%} cap: ${excess:,.0f} to the reserve")

    keep = start * max(cap - len(live), 0) + sum(
        max(start - s["dollars"], 0.0) for s in ledger.sleeves.values() if s.get("probation")
    )
    spare = ledger.reserve - keep
    while spare > 0.01:
        room = {
            n: max_sleeve * total - s["dollars"]
            for n, s in ledger.sleeves.items()
            if not s.get("probation") and s["dollars"] < max_sleeve * total - 0.01
        }
        if not room:
            break
        each = spare / len(room)
        given = 0.0
        for n, r in room.items():
            amount = min(each, r)
            _move(ledger, n, amount)
            given += amount
        spare -= given
        if given < 0.01:
            break
        events.append(f"spread ${given:,.0f} of spare reserve across {len(room)} sleeves")
    return events
