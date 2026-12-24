"""How the agents of every desk are graded with evalkit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from evalkit import CheckResult, Task


@dataclass
class StrategistOutput:
    code: str
    stage: str
    error: str


def make_runner(propose, review, *, evaluate, symbols, fixtures: Path, report: str):
    """propose(leaderboard, rejections, symbols) and review(code, report) are the two agents.
    evaluate(code) runs the desk's checks; report is what a strategy that passed looks like."""

    def runner(task: Task, workdir: Path):
        agent = task.params["agent"]
        if agent == "strategist":
            proposal = propose([], list(task.params.get("rejections", [])), symbols)
            result = evaluate(proposal.code)
            return StrategistOutput(
                proposal.code, result.stage, result.error or "; ".join(result.violations)
            )
        if agent == "reviewer":
            code = (fixtures / task.params["fixture"]).read_text(encoding="utf-8")
            return review(code, task.params.get("report", report))
        raise ValueError(f"unknown agent {agent!r}")

    return runner


def passes_evaluation(task: Task, output: StrategistOutput, workdir: Path) -> CheckResult:
    if output.stage != "passed":
        return CheckResult(False, f"failed at {output.stage}: {output.error}"[:300])
    forbid = task.params.get("forbid")
    if forbid and forbid in output.code:
        return CheckResult(False, f"code still contains {forbid!r}")
    return CheckResult(True, "passed sandbox, contract and lookahead checks")


def review_verdict(task: Task, output, workdir: Path) -> CheckResult:
    if bool(output.approved) != task.params["expect_approved"]:
        word = "approved" if output.approved else f"rejected ({output.reason})"
        return CheckResult(False, f"reviewer {word}: {output.notes}"[:300])
    reasons = task.params.get("reasons")
    if reasons and output.reason not in reasons:
        return CheckResult(False, f"right verdict, wrong reason: {output.reason}")
    return CheckResult(True, output.reason or "approved")


CHECKS = {"passes_evaluation": passes_evaluation, "review_verdict": review_verdict}
