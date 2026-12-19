"""Run the agent evals: each task several times, graded on the result.

uv run python run_evals.py                 # real agents, about 15 Claude calls
uv run python run_evals.py --dry-run       # stand-in agents, no Claude calls
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from evalkit import load_tasks, run_suite

from evals.checks import CHECKS, make_runner

README = Path("README.md")
START, END = "<!-- evals:start -->", "<!-- evals:end -->"


def dry_run_agents():
    from reviewbot import Verdict

    from trading.strategist.agent import Proposal

    baseline = Path("trading/strategies/baselines/ma_cross.py").read_text(encoding="utf-8")

    def propose(leaderboard, rejections, symbols):
        return Proposal("dry_ma_cross", "Trend baseline.", baseline, 0.0)

    def review(code, report):
        if "center=True" in code:
            return Verdict(False, "lookahead_bias", "centered window")
        return Verdict(True, None, "dry run")

    return propose, review


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--trials", type=int, default=None, help="override each task's trials")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--daily-cap", type=int, default=40)
    parser.add_argument("--only", default=None, help="run tasks whose id contains this text")
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args(argv)

    tasks = load_tasks("evals/tasks")
    if args.only:
        tasks = [t for t in tasks if args.only in t.id]

    if args.dry_run:
        propose, review = dry_run_agents()
    else:
        from trading.reviewer import review_candidate
        from trading.strategist.agent import propose as real_propose

        def propose(lb, rej, syms):
            return real_propose(lb, rej, syms, daily_cap=args.daily_cap)

        def review(code, report):
            return review_candidate(code, report, daily_cap=args.daily_cap)

    def show(trial):
        mark = "pass" if trial.passed else "FAIL"
        print(f"{mark}  {trial.task_id} #{trial.trial}  {trial.detail}")

    report = run_suite(
        tasks, make_runner(propose, review), CHECKS, trials=args.trials, on_trial=show
    )
    table = report.to_markdown()
    print("\n" + table)
    if not args.dry_run:
        report.write_jsonl("runs/evals.jsonl")
    if args.update_readme and README.exists():
        text = README.read_text(encoding="utf-8")
        new = re.sub(f"{START}.*?{END}", f"{START}\n{table}\n{END}", text, flags=re.S)
        README.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
