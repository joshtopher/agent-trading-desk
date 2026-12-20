"""Keep the live roster small and competitive.

At most ROSTER_CAP strategies trade at once. When the roster is over the cap (usually because a
new strategy was just approved), the one with the weakest held-out Sharpe today is benched:
its file moves to trading/strategies/benched/, and it keeps being rechecked. When a slot opens,
the best benched strategy that passes today's recheck comes back.

A strategy that joins the roster is on probation for PROBATION_DAYS: it trades at a small fixed
weight, so one lucky backtest can't take a big share on day one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

from trading.live.recheck import Check, load_state, save_state
from trading.pipeline import Paths

ROSTER_CAP = 8
PROBATION_DAYS = 14
GRANDFATHERED = "before probation"


@dataclass
class Roster:
    live: list[str] = field(default_factory=list)
    bench: list[str] = field(default_factory=list)
    probation: dict[str, str] = field(default_factory=dict)  # name -> date it ends
    moves: list[str] = field(default_factory=list)


def _score(check: Check) -> float:
    return float(check.holdout.get("sharpe", float("-inf"))) if check.holdout else float("-inf")


def update_roster(
    checks: list[Check],
    paths: Paths | None = None,
    *,
    cap: int = ROSTER_CAP,
    probation_days: int = PROBATION_DAYS,
    now: datetime | None = None,
) -> Roster:
    """Bench or promote strategies so at most `cap` are live. Updates each check's status."""
    paths = paths or Paths()
    now = now or datetime.now(UTC)
    today = now.date()
    state = load_state(paths)
    joined = state.setdefault("joined", {})
    bench_info = state.setdefault("bench", {})
    first_run = "probation_since" not in state
    state.setdefault("probation_since", today.isoformat())

    live = [c for c in checks if not c.retired and c.status == "live"]
    bench = [c for c in checks if not c.retired and c.status == "bench"]
    moves = []
    for c in live:
        if c.name not in joined:
            # Strategies already trading when probation was added keep their full share.
            joined[c.name] = GRANDFATHERED if first_run else today.isoformat()

    while len(live) > cap:
        newest_last = sorted(live, key=lambda c: (_score(c), joined.get(c.name) != GRANDFATHERED))
        weakest = newest_last[0]
        live.remove(weakest)
        (paths.approved / f"{weakest.name}.py").rename(
            _ensure(paths.benched) / f"{weakest.name}.py"
        )
        weakest.status = "bench"
        bench.append(weakest)
        joined.pop(weakest.name, None)
        bench_info[weakest.name] = {
            "date": today.isoformat(),
            "reason": f"roster full; weakest held-out Sharpe ({_score(weakest):.2f})",
        }
        moves.append(f"benched {weakest.name}")

    ready = sorted((c for c in bench if c.passed), key=_score, reverse=True)
    while len(live) < cap and ready:
        best = ready.pop(0)
        bench.remove(best)
        (paths.benched / f"{best.name}.py").rename(paths.approved / f"{best.name}.py")
        best.status = "live"
        live.append(best)
        bench_info.pop(best.name, None)
        joined[best.name] = today.isoformat()
        moves.append(f"brought back {best.name}")

    live_names = {c.name for c in live}
    state["joined"] = {k: v for k, v in joined.items() if k in live_names}
    probation = {}
    for name, start in state["joined"].items():
        if start == GRANDFATHERED:
            continue
        ends = date.fromisoformat(start) + timedelta(days=probation_days)
        if today < ends:
            probation[name] = ends.isoformat()
    save_state(paths, state)
    return Roster(
        live=sorted(live_names),
        bench=sorted(c.name for c in bench),
        probation=probation,
        moves=moves,
    )


def _ensure(folder):
    folder.mkdir(parents=True, exist_ok=True)
    return folder
