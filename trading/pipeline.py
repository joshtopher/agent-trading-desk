"""One round: propose, sandbox, lookahead test, duplicate check, backtest, bar, review, file it."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from trading.engine import duplicates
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
    def benched(self) -> Path:
        return self.root / "trading/strategies/benched"

    @property
    def roster(self) -> Path:
        return self.root / "runs/roster.json"

    @property
    def roster_log(self) -> Path:
        return self.root / "runs/roster.jsonl"

    @property
    def sleeves(self) -> Path:
        return self.root / "runs/sleeves.json"

    @property
    def allocation(self) -> Path:
        return self.root / "runs/allocation.json"

    @property
    def allocation_log(self) -> Path:
        return self.root / "runs/allocations.jsonl"

    @property
    def fingerprints(self) -> Path:
        return self.root / "runs/fingerprints"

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
    family: str = ""
    fixed: str = ""  # the code error the strategist fixed on its one retry, if any
    source: str = ""  # the signal source this round was asked to use, if any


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


HISTORY_LIMIT = 200  # newest ideas kept in the strategist's prompt
THESIS_CHARS = 140


def idea_history(paths: Paths) -> list[str]:
    """One short line per strategy ever tried, newest last: name, outcome, thesis."""
    live = {p.stem for p in paths.approved.glob("*.py")}
    retired = {p.stem for p in paths.retired.glob("*.py")}
    benched = {p.stem for p in paths.benched.glob("*.py")}
    lines = []
    for r in _read_jsonl(paths.rounds):
        if r["name"] in retired:
            outcome = "retired"
        elif r["name"] in benched:
            outcome = "benched"
        elif r["approved"] and r["name"] in live:
            outcome = "approved"
        else:
            outcome = f"rejected at {r['stage']}"
        thesis = " ".join(r.get("thesis", "").split())[:THESIS_CHARS]
        lines.append(f"{r['name']} ({outcome}): {thesis}")
    return lines[-HISTORY_LIMIT:]


RECENT_ROUNDS = 20  # the window for "used too much lately"
OVERUSED = 6  # a family with this many of the last RECENT_ROUNDS ideas is blocked

_FAMILY_WORDS = [
    ("calendar", ("turn of month", "turn-of-month", "monday", "halloween", "season", "weekday")),
    ("breakout", ("breakout", "donchian", "new high", "squeeze", "nr7", "range break")),
    (
        "dip_buying",
        (
            "dip",
            "pullback",
            "oversold",
            "reversal",
            "rebound",
            "snapback",
            "washout",
            "bounce",
            "down streak",
            "sell-off",
            "capitulation",
            "drop",
        ),
    ),
    ("volatility", ("volatility", "vol target", "vol-scaled", "atr")),
    ("time_series_momentum", ("momentum",)),
    ("trend_following", ("trend", "moving average", "sma")),
    ("volume", ("volume",)),
]


def infer_family(thesis: str) -> str:
    """Best guess at the family of an idea recorded before families were tracked."""
    text = thesis.lower()
    for family, words in _FAMILY_WORDS:
        if any(w in text for w in words):
            return family
    return "other"


def family_of(record: dict) -> str:
    return record.get("family") or infer_family(record.get("thesis", ""))


def family_counts(paths: Paths) -> tuple[dict[str, int], list[str]]:
    """(how often each family was tried, families blocked for being used too much lately)."""
    rounds = _read_jsonl(paths.rounds)
    counts: dict[str, int] = {}
    for r in rounds:
        counts[family_of(r)] = counts.get(family_of(r), 0) + 1
    recent: dict[str, int] = {}
    for r in rounds[-RECENT_ROUNDS:]:
        recent[family_of(r)] = recent.get(family_of(r), 0) + 1
    blocked = sorted(f for f, n in recent.items() if n >= OVERUSED and f != "other")
    return counts, blocked


def recent_rejections(paths: Paths) -> list[dict]:
    return [
        {"name": r["name"], "stage": r["stage"], "reason": r["reason"], "notes": r["notes"]}
        for r in _read_jsonl(paths.rejections)
    ]


def _unique_name(name: str, paths: Paths) -> str:
    folders = (paths.candidates, paths.approved, paths.benched, paths.retired)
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


def _save_backtest_curve(name, positions, bars, paths: Paths) -> None:
    """Keep the held-out equity curve for the dashboard."""
    from trading.engine.backtest import daily_returns

    daily, _ = daily_returns(positions, bars)
    _, holdout = split_index(daily.index)
    equity = (1 + daily.loc[holdout]).cumprod()
    path = paths.root / "runs/curves" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "dates": [d.strftime("%Y-%m-%d") for d in equity.index],
        "equity": [round(float(v), 5) for v in equity],
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def known_fingerprints(
    bars: dict[str, pd.DataFrame], paths: Paths, *, exclude: str = ""
) -> dict[str, duplicates.Fingerprint]:
    """Fingerprints of every strategy file kept so far (approved, retired or rejected).

    A file with no saved fingerprint yet is run once to make one. A file that fails the
    checks gets an empty placeholder, so it isn't run again every round.
    """
    index = next(iter(bars.values())).index
    train_idx, _ = split_index(index)
    out = {}
    for folder in (paths.approved, paths.benched, paths.retired, paths.candidates):
        for file in sorted(folder.glob("*.py")):
            name = file.stem
            if name == exclude or name in out:
                continue
            fp_path = paths.fingerprints / f"{name}.npz"
            if not fp_path.exists():
                evaluation = evaluate_candidate(file.read_text(encoding="utf-8"), bars)
                if evaluation.ok:
                    duplicates.save(
                        duplicates.fingerprint(evaluation.positions, train_idx), fp_path
                    )
                else:
                    fp_path.parent.mkdir(parents=True, exist_ok=True)
                    fp_path.write_bytes(b"")
            fp = duplicates.load(fp_path)
            if fp is not None:
                out[name] = fp
    return out


def describe_signals(paths: Paths) -> list[str]:
    from trading.sources.registry import describe_approved

    return describe_approved(paths.root)


def run_round(
    bars: dict[str, pd.DataFrame],
    *,
    propose: Callable,
    review: Callable,
    paths: Paths | None = None,
    fix: Callable | None = None,
    required_source: str | None = None,
) -> RoundRecord:
    paths = paths or Paths()
    paths.candidates.mkdir(parents=True, exist_ok=True)
    paths.approved.mkdir(parents=True, exist_ok=True)

    counts, blocked = family_counts(paths)
    proposal = propose(
        leaderboard(paths),
        recent_rejections(paths),
        sorted(bars),
        history=idea_history(paths),
        family_counts=counts,
        blocked_families=blocked,
        signal_columns=describe_signals(paths),
        **({"required_source": required_source} if required_source else {}),
    )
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
        family=getattr(proposal, "family", "") or infer_family(proposal.thesis),
    )

    record.source = required_source or ""
    if required_source and f"sig_{required_source}_" not in code:
        record.stage = record.reason = "ignored_source"
        record.notes = f"was asked to use sig_{required_source}_* columns but didn't"
        return _finish(record, paths)

    if record.family in blocked:
        record.stage = record.reason = "overused_family"
        record.notes = f"{record.family} was used too much lately; try another family"
        return _finish(record, paths)

    evaluation = evaluate_candidate(code, bars)
    if fix is not None and evaluation.stage in {"sandbox", "contract"}:
        # One retry for a plain code bug, so a good idea isn't lost to a missing import.
        error = evaluation.error
        code, fix_cost = fix(name, proposal.thesis, code, error)
        record.cost_usd += fix_cost or 0.0
        candidate_file.write_text(code, encoding="utf-8")
        evaluation = evaluate_candidate(code, bars)
        first = error.strip().splitlines()[-1][:120] if error.strip() else evaluation.stage
        record.fixed = first
    if not evaluation.ok:
        record.stage = evaluation.stage
        record.reason = "unsafe_code" if evaluation.stage == "static" else evaluation.stage
        detail = "; ".join(evaluation.violations) or evaluation.error
        record.notes = f"still failing after one fix: {detail}" if record.fixed else detail
        return _finish(record, paths)

    index = next(iter(bars.values())).index
    train_idx, holdout_idx = split_index(index)
    _save_backtest_curve(name, evaluation.positions, bars, paths)
    fp = duplicates.fingerprint(evaluation.positions, train_idx)
    match = duplicates.find_duplicate(fp, known_fingerprints(bars, paths, exclude=name))
    duplicates.save(fp, paths.fingerprints / f"{name}.npz")
    if match:
        record.stage = record.reason = "duplicate"
        record.notes = f"trades like {match[0]}: {match[1]}"
        return _finish(record, paths)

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


def _row(label: str, h: dict) -> str:
    return (
        f"| {label} | {h['total_return']:.1%} | {h['sharpe']:.2f} | "
        f"{h['max_drawdown']:.1%} | {h['trades']} |"
    )


def results_markdown(paths: Paths) -> str:
    """Today's numbers for every strategy still in play (from the newest recheck), else the
    numbers each approved idea had when it passed."""
    rounds = _read_jsonl(paths.rounds)
    if not rounds:
        return "No rounds yet."
    approved = [r for r in rounds if r["approved"]]
    lines = [
        f"{len(rounds)} ideas tried, about "
        f"${sum(r.get('cost_usd') or 0 for r in rounds):.2f} of Claude usage.",
        "",
        "| Strategy | Return | Sharpe | Worst drop | Trades |",
        "| --- | --- | --- | --- | --- |",
    ]
    checks = _read_jsonl(paths.roster_log)
    latest = checks[-1] if checks else None
    if latest and latest.get("checks"):
        lines.insert(1, "")
        lines.insert(
            2,
            "Numbers from the newest recheck, on the unseen months, with the wash sale rule.",
        )
        lines.append(_row("Buy and hold (benchmark)", latest["baseline_holdout"]))
        in_play = [c for c in latest["checks"] if not c.get("retired") and c.get("holdout")]
        for c in sorted(in_play, key=lambda c: -c["holdout"]["sharpe"]):
            label = c["name"] if c.get("status") != "bench" else f"{c['name']} (benched)"
            lines.append(_row(label, c["holdout"]))
    elif approved:
        lines.append(_row("Buy and hold (benchmark)", approved[-1]["baseline_holdout"]))
        for r in approved:
            lines.append(_row(r["name"], r["holdout"]))
    rejected = [r for r in rounds if not r["approved"]][-10:]
    if rejected:
        lines += [
            "",
            "**Latest rejections**",
            "",
            "| Strategy | Stopped at | Why |",
            "| --- | --- | --- |",
        ]
        lines += [f"| {r['name']} | {r['stage']} | {r['reason']} |" for r in rejected]
    return "\n".join(lines)
