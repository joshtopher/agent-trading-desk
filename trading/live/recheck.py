"""Daily recheck: test every approved strategy again on the newest data, and retire the ones
that keep failing the bar.

Strategies on the bench (see roster.py) are rechecked too, so they can come back.

A strategy that fails a safety check (static, sandbox, contract or lookahead) is retired at
once. One that only misses the bar gets a strike, and is retired after STRIKES_TO_RETIRE misses
in a row, so a single bad day doesn't throw out a strategy that still works.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pandas as pd

from trading.engine.backtest import run_backtest, split_index
from trading.engine.evaluate import evaluate_candidate
from trading.engine.gate import check_bar
from trading.pipeline import Paths, baseline_holdout

STRIKES_TO_RETIRE = 3
SAFETY_STAGES = {"static", "sandbox", "contract", "lookahead"}


@dataclass
class Check:
    name: str
    passed: bool
    stage: str  # "passed", "bar", or the safety stage it failed
    reasons: list[str] = field(default_factory=list)
    holdout: dict = field(default_factory=dict)
    holdout_no_wash: dict = field(default_factory=dict)  # the same, ignoring the wash sale rule
    strikes: int = 0
    retired: bool = False
    status: str = "live"  # "live" (in approved/) or "bench" (in benched/)
    positions: dict[str, pd.Series] = field(default_factory=dict, repr=False)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "passed": self.passed,
            "stage": self.stage,
            "reasons": self.reasons,
            "holdout": self.holdout,
            "holdout_no_wash": self.holdout_no_wash,
            "strikes": self.strikes,
            "retired": self.retired,
            "status": self.status,
        }


def load_state(paths: Paths) -> dict:
    if paths.roster.exists():
        return json.loads(paths.roster.read_text(encoding="utf-8"))
    return {"strikes": {}, "retired": {}}


def save_state(paths: Paths, state: dict) -> None:
    paths.roster.parent.mkdir(parents=True, exist_ok=True)
    paths.roster.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def recheck(
    bars: dict[str, pd.DataFrame],
    paths: Paths | None = None,
    *,
    strikes_to_retire: int = STRIKES_TO_RETIRE,
    now: datetime | None = None,
) -> list[Check]:
    """Recheck every file in approved/ and benched/, move retired ones to retired/, and log
    the result."""
    paths = paths or Paths()
    now = now or datetime.now(UTC)
    state = load_state(paths)
    index = next(iter(bars.values())).index
    _, holdout_idx = split_index(index)
    baseline = baseline_holdout(bars)

    checks = []
    files = [(p, "live") for p in sorted(paths.approved.glob("*.py"))]
    files += [(p, "bench") for p in sorted(paths.benched.glob("*.py"))]
    for path, status in files:
        name = path.stem
        evaluation = evaluate_candidate(path.read_text(encoding="utf-8"), bars)
        if not evaluation.ok:
            check = Check(
                name,
                False,
                evaluation.stage,
                [evaluation.error or "; ".join(evaluation.violations)],
            )
            check.strikes = strikes_to_retire  # safety failures retire at once
        else:
            result = run_backtest(evaluation.positions, bars, period=holdout_idx)
            gate = check_bar(result, baseline)
            check = Check(
                name,
                gate.passed,
                "passed" if gate.passed else "bar",
                gate.reasons,
                result.as_dict(),
                positions=evaluation.positions,
            )
            check.holdout_no_wash = run_backtest(
                evaluation.positions, bars, period=holdout_idx, wash_rule=False
            ).as_dict()
            check.strikes = 0 if gate.passed else state["strikes"].get(name, 0) + 1
        check.status = status

        if check.strikes >= strikes_to_retire:
            check.retired = True
            paths.retired.mkdir(parents=True, exist_ok=True)
            path.rename(paths.retired / path.name)
            state["retired"][name] = {
                "date": now.date().isoformat(),
                "stage": check.stage,
                "reason": check.reasons[0] if check.reasons else "",
            }
            state["strikes"].pop(name, None)
            state.get("bench", {}).pop(name, None)
            state.get("joined", {}).pop(name, None)
        else:
            state["strikes"][name] = check.strikes
        checks.append(check)

    live = {c.name for c in checks if not c.retired}
    state["strikes"] = {k: v for k, v in state["strikes"].items() if k in live}
    state["updated"] = now.isoformat(timespec="seconds")
    save_state(paths, state)
    with paths.roster_log.open("a", encoding="utf-8") as f:
        record = {
            "ts": now.isoformat(timespec="seconds"),
            "baseline_holdout": baseline.as_dict(),
            "checks": [c.as_dict() for c in checks],
        }
        f.write(json.dumps(record) + "\n")
    return checks
