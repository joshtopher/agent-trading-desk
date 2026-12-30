"""One round: propose, sandbox, lookahead test, duplicate check, backtest, bar, review, file it."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from trading.core import duplicates
from trading.core.desk import Desk
from trading.core.gate import MIN_TRADES, check_bar, check_extra_year
from trading.core.metrics import BacktestResult, curve
from trading.core.paths import Paths, append_jsonl, read_jsonl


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
    drafts: int = 1  # versions tried on the training period; only the best took the final test
    fixed: str = ""  # the code error the strategist fixed on its one retry, if any
    source: str = ""  # the signal source this round was asked to use, if any
    kind: str = ""  # the kind of strategy, on a desk that rotates through several
    details: dict = field(default_factory=dict)  # facts the desk wants on the dashboard
    how: str = ""  # "new" or "evolved", on a desk that does both
    parents: list = field(default_factory=list)  # the ideas an evolved one was made from
    change: str = ""  # what was changed in them
    wish: str = ""  # data the strategist would like to have
    extra_year: dict = field(default_factory=dict)  # results on the year before the final test


# Left out of the log when empty, since not every desk uses them.
OPTIONAL = ("details", "how", "parents", "change", "wish", "extra_year")


# ---------- what the strategist is told ----------
#
# The final test runs on the unseen months. The strategist learns whether an idea passed it, and
# nothing else: with the scores it could tune new ideas to those months. So the next three
# functions build what it reads from named fields, and leave out anything not listed here.

# Checks that run before the final test, so their notes can't mention its scores.
EARLY_STAGES = {
    "ignored_source",
    "overused_family",
    "static",
    "sandbox",
    "contract",
    "lookahead",
    "duplicate",
    "ignored_kind",
    "training",
}
FAILED = "failed the final test"
TURNED_DOWN = "turned down by the reviewer"


def leaderboard(paths: Paths) -> list[dict]:
    """Every idea that passed, best training period first. Ones on the bench are included: which
    of them trade now depends on the unseen months."""
    passed = {p.stem for folder in (paths.approved, paths.benched) for p in folder.glob("*.py")}
    approved = [r for r in read_jsonl(paths.rounds) if r["approved"] and r["name"] in passed]
    rescored = rescored_training(paths)
    out = [
        {"name": r["name"], "thesis": r["thesis"], "train": _training(r, rescored)}
        for r in approved
    ]
    return sorted(out, key=lambda r: r["train"].get("sharpe", 0), reverse=True)


def rescored_training(paths: Paths) -> dict[str, dict]:
    """{name: training period results} from the newest re-test. They replace the ones an idea got
    when it was new, which may come from older prices or rules."""
    if not paths.retest.exists():
        return {}
    results = json.loads(paths.retest.read_text(encoding="utf-8")).get("results", [])
    return {r["name"]: r["train"] for r in results if r.get("train")}


def _training(record: dict, rescored: dict[str, dict]) -> dict:
    train = rescored.get(record["name"]) or record.get("train") or {}
    return {f.name: train[f.name] for f in fields(BacktestResult) if f.name in train}


HISTORY_LIMIT = 200  # newest ideas kept in the strategist's prompt
THESIS_CHARS = 140


def idea_history(paths: Paths) -> list[str]:
    """One short line per strategy ever tried, newest last: name, outcome, thesis."""
    passed = {p.stem for folder in (paths.approved, paths.benched) for p in folder.glob("*.py")}
    lines = []
    for r in read_jsonl(paths.rounds):
        if r["name"] in passed:
            outcome = "approved"
        elif r["stage"] in EARLY_STAGES:
            outcome = f"rejected at {r['stage']}"
        elif r["stage"] == "review" and not r["approved"]:
            outcome = TURNED_DOWN
        else:  # including approved ones that failed it later and were retired
            outcome = FAILED
        thesis = " ".join(r.get("thesis", "").split())[:THESIS_CHARS]
        lines.append(f"{r['name']} ({outcome}): {thesis}")
    return lines[-HISTORY_LIMIT:]


RECENT_ROUNDS = 20  # the window for "used too much lately"
OVERUSED = 6  # a family with this many of the last RECENT_ROUNDS ideas is blocked
NEVER_BLOCKED = {"other", "wild"}  # these hold ideas that have little in common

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
    rounds = read_jsonl(paths.rounds)
    counts: dict[str, int] = {}
    for r in rounds:
        counts[family_of(r)] = counts.get(family_of(r), 0) + 1
    recent: dict[str, int] = {}
    for r in rounds[-RECENT_ROUNDS:]:
        recent[family_of(r)] = recent.get(family_of(r), 0) + 1
    blocked = sorted(f for f, n in recent.items() if n >= OVERUSED and f not in NEVER_BLOCKED)
    return counts, blocked


def evolve_next(paths: Paths) -> bool:
    """Whether the next idea should come from the best ones so far, to make half of them do. When
    both kinds are level a brand new one goes first, so an odd one out is new."""
    how = [r.get("how") for r in read_jsonl(paths.rounds)]
    return how.count("evolved") < how.count("new")


def recent_rejections(paths: Paths) -> list[dict]:
    """Rejected ideas, oldest first. Past the early checks there are no notes, since those quote
    the final test's scores. The idea's training period results are given instead."""
    rescored = rescored_training(paths)
    out = []
    for r in read_jsonl(paths.rejections):
        if r["stage"] in EARLY_STAGES:
            told = {"stage": r["stage"], "reason": r["reason"], "notes": r["notes"]}
        elif r["stage"] == "review":
            told = {"stage": TURNED_DOWN, "reason": r["reason"], "train": _training(r, rescored)}
        else:
            told = {"stage": FAILED, "reason": "the final test", "train": _training(r, rescored)}
        out.append({"name": r["name"], **told})
    return out


def _unique_name(name: str, paths: Paths) -> str:
    folders = (paths.candidates, paths.approved, paths.benched, paths.retired)
    taken = {p.stem for folder in folders for p in folder.glob("*.py")}
    candidate, i = name, 2
    while candidate in taken:
        candidate, i = f"{name}_{i}", i + 1
    return candidate


def _save_backtest_curve(name, returns: pd.Series, holdout, paths: Paths) -> None:
    """Keep the held-out equity curve for the dashboard."""
    paths.curves.mkdir(parents=True, exist_ok=True)
    path = paths.curves / f"{name}.json"
    path.write_text(json.dumps(curve(returns.loc[holdout])), encoding="utf-8")


def known_fingerprints(
    desk: Desk, data: Any, paths: Paths, *, exclude: str = ""
) -> dict[str, duplicates.Fingerprint]:
    """Fingerprints of every strategy file kept so far (approved, retired or rejected).

    A file with no saved fingerprint yet is run once to make one. A file that fails the
    checks gets an empty placeholder, so it isn't run again every round.
    """
    train_idx, _ = desk.split(data)
    out = {}
    for folder in (paths.approved, paths.benched, paths.retired, paths.candidates):
        for file in sorted(folder.glob("*.py")):
            name = file.stem
            if name == exclude or name in out:
                continue
            fp_path = paths.fingerprints / f"{name}.npz"
            if not fp_path.exists():
                evaluation = desk.evaluate(file.read_text(encoding="utf-8"), data)
                if evaluation.ok:
                    daily = desk.daily_positions(evaluation.positions, data)
                    duplicates.save(duplicates.fingerprint(daily, train_idx), fp_path)
                else:
                    fp_path.parent.mkdir(parents=True, exist_ok=True)
                    fp_path.write_bytes(b"")
            fp = duplicates.load(fp_path)
            if fp is not None:
                out[name] = fp
    return out


def run_round(
    desk: Desk,
    data: Any,
    *,
    propose: Callable,
    review: Callable,
    paths: Paths | None = None,
    fix: Callable | None = None,
    required_source: str | None = None,
    improve: Callable | None = None,
) -> RoundRecord:
    paths = paths or Paths(desk=desk.name)
    paths.candidates.mkdir(parents=True, exist_ok=True)
    paths.approved.mkdir(parents=True, exist_ok=True)

    counts, blocked = family_counts(paths)
    kind = next_kind(desk, paths)
    proposal = propose(
        leaderboard(paths),
        recent_rejections(paths),
        desk.symbols(data),
        history=idea_history(paths),
        family_counts=counts,
        blocked_families=blocked,
        signal_columns=desk.signal_columns(paths.root),
        **({"required_source": required_source} if required_source else {}),
        **({"required_kind": kind} if kind else {}),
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

    for extra in ("how", "parents", "change", "wish"):
        setattr(record, extra, getattr(proposal, extra, "") or getattr(record, extra))
    record.source = required_source or ""
    record.kind = desk.kind_of(code) or ""
    if required_source and f"sig_{required_source}_" not in code:
        record.stage = record.reason = "ignored_source"
        record.notes = f"was asked to use sig_{required_source}_* columns but didn't"
        return _finish(record, paths)

    if kind and desk.kind_of(code) not in (kind, None):
        record.stage = record.reason = "ignored_kind"
        record.notes = f"was asked for {kind} but used {desk.kind_of(code)}"
        return _finish(record, paths)

    if record.family in blocked and record.how != "evolved":
        record.stage = record.reason = "overused_family"
        record.notes = f"{record.family} was used too much lately; try another family"
        return _finish(record, paths)

    evaluation = desk.evaluate(code, data)
    if fix is not None and evaluation.stage in {"sandbox", "contract"}:
        # One retry for a plain code bug, so a good idea isn't lost to a missing import.
        error = evaluation.error
        code, fix_cost = fix(name, proposal.thesis, code, error)
        record.cost_usd += fix_cost or 0.0
        candidate_file.write_text(code, encoding="utf-8")
        evaluation = desk.evaluate(code, data)
        first = error.strip().splitlines()[-1][:120] if error.strip() else evaluation.stage
        record.fixed = first
    if not evaluation.ok:
        record.stage = evaluation.stage
        record.reason = "unsafe_code" if evaluation.stage == "static" else evaluation.stage
        detail = "; ".join(evaluation.violations) or evaluation.error
        record.notes = f"still failing after one fix: {detail}" if record.fixed else detail
        return _finish(record, paths)

    if desk.revisions and improve is not None:
        code, evaluation = _improve(desk, data, record, code, evaluation, improve)
        if not code.lstrip().startswith('"""'):
            code = header + code
        record.details = desk.details(evaluation.positions)
        candidate_file.write_text(code, encoding="utf-8")
        if record.train["sharpe"] <= 0:
            record.stage, record.reason = "training", "loses_in_training"
            record.notes = f"lost money on the training period in all {record.drafts} versions"
            return _finish(record, paths)

    record.details = desk.details(evaluation.positions)
    train_idx, holdout_idx = desk.split(data)
    fp = duplicates.fingerprint(desk.daily_positions(evaluation.positions, data), train_idx)
    match = duplicates.find_duplicate(fp, known_fingerprints(desk, data, paths, exclude=name))
    duplicates.save(fp, paths.fingerprints / f"{name}.npz")
    if match:
        record.stage = record.reason = "duplicate"
        record.notes = f"trades like {match[0]}: {match[1]}"
        return _finish(record, paths)

    returns = desk.daily_returns(evaluation.positions, data)
    _save_backtest_curve(name, returns, holdout_idx, paths)
    record.train = desk.backtest(evaluation.positions, data, period=train_idx).as_dict()
    holdout = desk.backtest(evaluation.positions, data, period=holdout_idx)
    baseline = desk.benchmark(data, holdout_idx)
    record.holdout, record.baseline_holdout = holdout.as_dict(), baseline.as_dict()

    gate = check_bar(holdout, baseline)
    if not gate.passed:
        record.stage, record.reason = "bar", gate.reasons[0].split(":")[0]
        record.notes = "; ".join(gate.reasons)
        return _finish(record, paths)

    extra_report = ""
    year = desk.extra_year(data)
    if len(year):
        result = desk.backtest(evaluation.positions, data, period=year)
        held = desk.benchmark(data, year)
        record.extra_year = {"idea": result.as_dict(), "baseline": held.as_dict()}
        gate = check_extra_year(result, held)
        if not gate.passed:
            record.stage, record.reason = "extra_year", gate.reasons[0].split(":")[0]
            record.notes = "; ".join(gate.reasons)
            return _finish(record, paths)
        extra_report = (
            f"The year before the held-out period: {record.extra_year['idea']}\n"
            f"{desk.benchmark_name} on that year: {record.extra_year['baseline']}\n"
        )

    report = (
        f"Training period: {record.train}\nHeld-out period: {record.holdout}\n"
        f"{desk.benchmark_name} on held-out: {record.baseline_holdout}\n"
        f"{extra_report}"
        f"Versions tried on the training period before this one test: {record.drafts}.\n"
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


def next_kind(desk: Desk, paths: Paths) -> str | None:
    """The kind tried least so far, so every kind gets a turn."""
    if not desk.kinds:
        return None
    tried = [
        r.get("kind") or desk.kind_of(_code(r["name"], paths)) for r in read_jsonl(paths.rounds)
    ]
    return min(desk.kinds, key=lambda k: (tried.count(k), desk.kinds.index(k)))


def _code(name: str, paths: Paths) -> str:
    for folder in (paths.approved, paths.benched, paths.retired, paths.candidates):
        file = folder / f"{name}.py"
        if file.exists():
            return file.read_text(encoding="utf-8")
    return ""


def _improve(desk, data, record, code, evaluation, improve):
    """Let the strategist rework its idea using training results, and keep the version that did
    best there. The unseen months aren't touched until one version is chosen."""
    train_idx, holdout_idx = desk.split(data)
    # The pace the final test asks for.
    enough = max(MIN_TRADES * len(train_idx) / len(holdout_idx), 1)

    def score(result):
        return (min(result.trades / enough, 1.0) if result.sharpe > 0 else 1.0) * result.sharpe

    result, notes = desk.training_report(evaluation.positions, data)
    best = (score(result), result, code, evaluation)
    latest = (code, result, notes)
    for _ in range(desk.revisions):
        code, result, notes = latest
        told = f"{result.as_dict()}\n{notes}\nTrades needed at this pace: at least {enough:.0f}."
        new_code, cost = improve(record.name, record.thesis, code, told)
        record.cost_usd += cost or 0.0
        record.drafts += 1
        if desk.kind_of(new_code) != desk.kind_of(code):
            continue
        new_evaluation = desk.evaluate(new_code, data)
        if not new_evaluation.ok:
            continue
        result, notes = desk.training_report(new_evaluation.positions, data)
        latest = (new_code, result, notes)
        if score(result) > best[0]:
            best = (score(result), result, new_code, new_evaluation)
    record.train = best[1].as_dict()
    return best[2], best[3]


def _finish(record: RoundRecord, paths: Paths) -> RoundRecord:
    data = record.__dict__.copy()
    for optional in OPTIONAL:
        if not data[optional]:
            del data[optional]
    append_jsonl(paths.rounds, data)
    if not record.approved:
        append_jsonl(paths.rejections, data)
    return record


def _row(label: str, h: dict) -> str:
    return (
        f"| {label} | {h['total_return']:.1%} | {h['sharpe']:.2f} | "
        f"{h['max_drawdown']:.1%} | {h['trades']} |"
    )


def results_markdown(paths: Paths) -> str:
    """Today's numbers for every strategy still in play (from the newest recheck), else the
    numbers each approved idea had when it passed."""
    rounds = read_jsonl(paths.rounds)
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
    checks = read_jsonl(paths.roster_log)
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
    else:
        lines[-2:] = ["None has passed every check yet."]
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
