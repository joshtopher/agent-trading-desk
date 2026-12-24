"""Runner and checks that connect the stock desk's agents to evalkit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from evalkit import CheckResult, Task

from trading.stocks.engine.data import synthetic_universe
from trading.stocks.engine.evaluate import evaluate_candidate
from trading.stocks.run_round import make_agents

FIXTURES = Path(__file__).parent / "fixtures"
PASSING_REPORT = (
    "Training period: {'total_return': 0.41, 'sharpe': 0.82, 'max_drawdown': 0.14, 'trades': 61}\n"
    "Held-out period: {'total_return': 0.06, 'sharpe': 0.91, 'max_drawdown': 0.07, 'trades': 24}\n"
    "Buy-and-hold on held-out: {'total_return': 0.05, 'sharpe': 0.6, 'max_drawdown': 0.12}\n"
    "Sandbox, contract and lookahead checks passed."
)


@dataclass
class StrategistOutput:
    code: str
    stage: str
    error: str


def dry_run_agents():
    from reviewbot import Verdict

    from trading.core.strategist import Proposal

    baseline = Path("trading/stocks/strategies/baselines/ma_cross.py").read_text(encoding="utf-8")

    def propose(leaderboard, rejections, symbols):
        return Proposal("dry_ma_cross", "Trend baseline.", baseline, 0.0)

    def review(code, report):
        if "center=True" in code:
            return Verdict(False, "lookahead_bias", "centered window")
        return Verdict(True, None, "dry run")

    return propose, review


def real_agents(daily_cap: int, paths):
    return make_agents(False, daily_cap, None, paths)


def make_runner(propose, review, bars=None):
    """propose(leaderboard, rejections, symbols) and review(code, report) are the two agents."""
    bars = bars or synthetic_universe(("AAA", "BBB", "SPY"), n=500)

    def runner(task: Task, workdir: Path):
        agent = task.params["agent"]
        if agent == "strategist":
            proposal = propose([], list(task.params.get("rejections", [])), sorted(bars))
            result = evaluate_candidate(proposal.code, bars)
            return StrategistOutput(
                proposal.code, result.stage, result.error or "; ".join(result.violations)
            )
        if agent == "reviewer":
            code = (FIXTURES / task.params["fixture"]).read_text(encoding="utf-8")
            return review(code, task.params.get("report", PASSING_REPORT))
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
