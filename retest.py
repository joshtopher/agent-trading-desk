"""Re-test every saved strategy under today's rules, and pick the best roster from scratch.

The first roster was picked under older rules (10 stocks, no wash sale rule). This script:

1. Re-runs every saved strategy that didn't fail a safety check (sandbox, peeking, copy) on
   the full stock list, with the wash sale rule, on the unseen months.
2. Sends the ones that now clear the bar to the reviewer (Claude), under --daily-cap.
3. Makes the best --roster-cap of the approved ones (by Sharpe) the new roster, with full
   starting sleeves and no probation. Other approved ones go to the bench. Strategies that
   were trading but no longer clear the bar are retired.

Results go to runs/retest.json. No orders are sent.

uv run python retest.py --dry-run --synthetic    # fake data, fake reviewer
uv run python retest.py --daily-cap 240          # the real thing
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from agentcall import AgentCallError, DailyCapExceeded

from trading import pipeline
from trading.engine.backtest import run_backtest, split_index
from trading.engine.data import DEFAULT_SYMBOLS, load_bars, synthetic_universe
from trading.engine.evaluate import evaluate_candidate
from trading.engine.gate import check_bar
from trading.live.recheck import load_state, save_state
from trading.live.roster import FILLING, ROSTER_CAP

SKIP_STAGES = {
    "static",
    "sandbox",
    "contract",
    "lookahead",
    "duplicate",
    "overused_family",
    "ignored_source",
}


def saved_strategies(paths: pipeline.Paths) -> dict:
    """{name: (file, status folder)} for every strategy whose code is kept."""
    out = {}
    for folder, status in (
        (paths.approved, "live"),
        (paths.benched, "bench"),
        (paths.retired, "retired"),
        (paths.candidates, "rejected"),
    ):
        for f in sorted(folder.glob("*.py")):
            out.setdefault(f.stem, (f, status))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--daily-cap", type=int, default=40)
    parser.add_argument("--roster-cap", type=int, default=ROSTER_CAP)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="approve without Claude")
    parser.add_argument("--root", default=".", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    paths = pipeline.Paths(Path(args.root))
    now = datetime.now(UTC)
    bars = synthetic_universe() if args.synthetic else load_bars(DEFAULT_SYMBOLS, refresh=True)
    index = next(iter(bars.values())).index
    _, holdout_idx = split_index(index)
    baseline = pipeline.baseline_holdout(bars)

    if args.dry_run:
        from reviewbot import Verdict

        def review(code, report):
            return Verdict(approved=True, reason=None, notes="dry run")
    else:
        from trading.reviewer import review_candidate

        def review(code, report):
            return review_candidate(code, report, daily_cap=args.daily_cap)

    first = {}
    for r in pipeline._read_jsonl(paths.rounds):
        first.setdefault(r["name"], r)
    saved = saved_strategies(paths)
    results, approved = [], []
    capped = False
    for name, (file, status) in saved.items():
        old = first.get(name, {})
        if old.get("stage") in SKIP_STAGES and status == "rejected":
            continue
        entry = {
            "name": name,
            "was": status,
            "before": old.get("holdout") or {},
            "stage_before": old.get("stage", ""),
        }
        code = file.read_text(encoding="utf-8")
        evaluation = evaluate_candidate(code, bars)
        if not evaluation.ok:
            entry |= {"after": {}, "result": f"failed {evaluation.stage}"}
            results.append(entry)
            continue
        holdout = run_backtest(evaluation.positions, bars, period=holdout_idx)
        gate = check_bar(holdout, baseline)
        entry["after"] = holdout.as_dict()
        if not gate.passed:
            entry["result"] = "misses the bar: " + gate.reasons[0].split(":")[0]
            results.append(entry)
            continue
        if capped:
            entry["result"] = "clears the bar; not reviewed (call limit reached)"
            results.append(entry)
            continue
        report = (
            f"Held-out period, {len(bars)} stocks, wash sale rule applied: {entry['after']}\n"
            f"Buy-and-hold on held-out: {baseline.as_dict()}\n"
            "Sandbox, contract and lookahead checks passed."
        )
        try:
            verdict = review(code, report)
        except DailyCapExceeded:
            capped = True
            entry["result"] = "clears the bar; not reviewed (call limit reached)"
            results.append(entry)
            continue
        except AgentCallError as exc:
            entry["result"] = f"clears the bar; review failed ({str(exc)[:60]})"
            results.append(entry)
            continue
        if verdict.approved:
            entry["result"] = "approved"
            approved.append((holdout.sharpe, name, file))
        else:
            entry["result"] = f"reviewer said no: {verdict.reason or 'rejected'}"
        results.append(entry)

    approved.sort(reverse=True)
    chosen = {name for _, name, _ in approved[: args.roster_cap]}
    benched = {name for _, name, _ in approved[args.roster_cap :]}
    state = load_state(paths)
    state.setdefault("bench", {})
    state.setdefault("retired", {})
    for entry in results:
        name = entry["name"]
        file, status = saved[name]
        if name in chosen:
            target, entry["now"] = paths.approved, "roster"
        elif name in benched:
            target, entry["now"] = paths.benched, "bench"
            state["bench"][name] = {
                "date": now.date().isoformat(),
                "reason": "re-test: approved, outside the best 8",
            }
        elif status in {"live", "bench"}:
            target, entry["now"] = paths.retired, "retired"
            state["retired"][name] = {
                "date": now.date().isoformat(),
                "stage": "retest",
                "reason": f"re-test: {entry['result']}",
            }
            state["bench"].pop(name, None)
        else:
            entry["now"] = status
            continue
        target.mkdir(parents=True, exist_ok=True)
        if file.parent != target:
            file.rename(target / file.name)
    state["joined"] = {name: FILLING for name in chosen}
    state["strikes"] = {}
    state["roster_was_full"] = len(chosen) >= args.roster_cap
    save_state(paths, state)
    if paths.sleeves.exists():
        paths.sleeves.unlink()  # the next live loop opens fresh, equal sleeves

    out = {
        "ts": now.isoformat(timespec="seconds"),
        "stocks": len(bars),
        "baseline": baseline.as_dict(),
        "results": results,
    }
    (paths.root / "runs").mkdir(parents=True, exist_ok=True)
    (paths.root / "runs/retest.json").write_text(json.dumps(out, indent=1) + "\n", "utf-8")
    for e in results:
        b = e["before"].get("sharpe")
        a = e.get("after", {}).get("sharpe")
        print(f"{e['name']}: was {e['was']}, Sharpe {b} -> {a}; {e['result']}; now {e.get('now')}")
    print(f"\nRoster: {sorted(chosen)}\nBench: {sorted(benched)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
