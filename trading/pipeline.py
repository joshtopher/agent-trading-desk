"""One round: propose, sandbox, lookahead test, backtest, bar, review, file it."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from trading.engine.backtest import BacktestResult, run_backtest, split_index
from trading.engine.evaluate import evaluate_candidate
from trading.engine.gate import check_bar
from trading.strategies.baselines import buy_and_hold


@dataclass
class Paths:
    root: Path = Path(".")

    @property
    def candidates(self) -> Path:
        return self.root / "trading/strategies/candidates"

    @property
    def approved(self) -> Path:
        return self.root / "trading/strategies/approved"

    @property
    def retired(self) -> Path:
        return self.root / "trading/strategies/retired"

    @property
    def roster(self) -> Path:
        return self.root / "runs/roster.json"

    @property
    def roster_log(self) -> Path:
        return self.root / "runs/roster.jsonl"

    @property
    def allocation(self) -> Path:
        return self.root / "runs/allocation.json"

    @property
    def allocation_log(self) -> Path:
        return self.root / "runs/allocations.jsonl"

    @property
    def rounds(self) -> Path:
        return self.root / "runs/rounds.jsonl"

    @property
    def rejections(self) -> Path:
        return self.root / "runs/rejections.jsonl"


@dataclass
class RoundRecord:
    ts: str
    name: str
    thesis: str
    approved: bool
    stage: str
    reason: str = ""
    notes: str = ""
    train: dict = field(default_factory=dict)
    holdout: dict = field(default_factory=dict)
    baseline_holdout: dict = field(default_factory=dict)
    cost_usd: float = 0.0


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def leaderboard(paths: Paths) -> list[dict]:
    live = {p.stem for p in paths.approved.glob("*.py")}
    approved = [r for r in _read_jsonl(paths.rounds) if r["approved"] and r["name"] in live]
    approved.sort(key=lambda r: r["train"].get("sharpe", 0), reverse=True)
    # Only training-period numbers go back to the strategist.
    return [{"name": r["name"], "thesis": r["thesis"], "train": r["train"]} for r in approved]


def recent_rejections(paths: Paths) -> list[dict]:
    return [
        {"name": r["name"], "stage": r["stage"], "reason": r["reason"], "notes": r["notes"]}
        for r in _read_jsonl(paths.rejections)
    ]


def _unique_name(name: str, paths: Paths) -> str:
    folders = (paths.candidates, paths.approved, paths.retired)
    taken = {p.stem for folder in folders for p in folder.glob("*.py")}
    candidate, i = name, 2
    while candidate in taken:
        candidate, i = f"{name}_{i}", i + 1
    return candidate


def baseline_holdout(bars: dict[str, pd.DataFrame]) -> BacktestResult:
    index = next(iter(bars.values())).index
    _, holdout = split_index(index)
    positions = {s: buy_and_hold.generate_signals(df) for s, df in bars.items()}
    return run_backtest(positions, bars, period=holdout)


def run_round(
    bars: dict[str, pd.DataFrame],
    *,
    propose: Callable,
    review: Callable,
    paths: Paths | None = None,
) -> RoundRecord:
    paths = paths or Paths()
    paths.candidates.mkdir(parents=True, exist_ok=True)
    paths.approved.mkdir(parents=True, exist_ok=True)

    proposal = propose(leaderboard(paths), recent_rejections(paths), sorted(bars))
    name = _unique_name(proposal.name, paths)
    header = f'"""{name}: {proposal.thesis}"""\n\n'
    code = proposal.code if proposal.code.lstrip().startswith('"""') else header + proposal.code
    candidate_file = paths.candidates / f"{name}.py"
    candidate_file.write_text(code, encoding="utf-8")

    record = RoundRecord(
        ts=datetime.now(UTC).isoformat(timespec="seconds"),
        name=name,
        thesis=proposal.thesis,
        approved=False,
        stage="",
        cost_usd=proposal.cost_usd or 0.0,
    )

    evaluation = evaluate_candidate(code, bars)
    if not evaluation.ok:
        record.stage = evaluation.stage
        record.reason = "unsafe_code" if evaluation.stage == "static" else evaluation.stage
        record.notes = "; ".join(evaluation.violations) or evaluation.error
        return _finish(record, paths)

    index = next(iter(bars.values())).index
    train_idx, holdout_idx = split_index(index)
    record.train = run_backtest(evaluation.positions, bars, period=train_idx).as_dict()
    holdout = run_backtest(evaluation.positions, bars, period=holdout_idx)
    baseline = baseline_holdout(bars)
    record.holdout, record.baseline_holdout = holdout.as_dict(), baseline.as_dict()

    gate = check_bar(holdout, baseline)
    if not gate.passed:
        record.stage, record.reason = "bar", gate.reasons[0].split(":")[0]
        record.notes = "; ".join(gate.reasons)
        return _finish(record, paths)

    report = (
        f"Training period: {record.train}\nHeld-out period: {record.holdout}\n"
        f"Buy-and-hold on held-out: {record.baseline_holdout}\n"
        "Sandbox, contract and lookahead checks passed."
    )
    verdict = review(code, report)
    record.cost_usd += verdict.cost_usd or 0.0
    record.stage = "review"
    record.notes = verdict.notes
    if verdict.approved:
        record.approved = True
        candidate_file.rename(paths.approved / candidate_file.name)
    else:
        record.reason = verdict.reason or "rejected"
    return _finish(record, paths)


def _finish(record: RoundRecord, paths: Paths) -> RoundRecord:
    data = record.__dict__.copy()
    _append(paths.rounds, data)
    if not record.approved:
        _append(paths.rejections, data)
    return record


def results_markdown(paths: Paths) -> str:
    rounds = _read_jsonl(paths.rounds)
    if not rounds:
        return "No rounds yet."
    approved = [r for r in rounds if r["approved"]]
    lines = [
        f"{len(rounds)} rounds, {len(approved)} approved, "
        f"estimated model spend ${sum(r.get('cost_usd') or 0 for r in rounds):.2f}.",
        "",
        "| Strategy | Held-out return | Sharpe | Max drawdown | Trades |",
        "| --- | --- | --- | --- | --- |",
    ]
    if approved:
        base = approved[-1]["baseline_holdout"]
        lines.append(
            f"| Buy-and-hold (baseline) | {base['total_return']:.1%} | {base['sharpe']:.2f} | "
            f"{base['max_drawdown']:.1%} | {base['trades']} |"
        )
    retired = {p.stem for p in paths.retired.glob("*.py")}
    for r in approved:
        h = r["holdout"]
        label = f"{r['name']} (retired)" if r["name"] in retired else r["name"]
        lines.append(
            f"| {label} | {h['total_return']:.1%} | {h['sharpe']:.2f} | "
            f"{h['max_drawdown']:.1%} | {h['trades']} |"
        )
    rejected = [r for r in rounds if not r["approved"]][-10:]
    if rejected:
        lines += [
            "",
            "**Recent rejections**",
            "",
            "| Strategy | Caught at | Reason |",
            "| --- | --- | --- |",
        ]
        lines += [f"| {r['name']} | {r['stage']} | {r['reason']} |" for r in rejected]
    return "\n".join(lines)
