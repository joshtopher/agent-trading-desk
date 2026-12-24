"""Run the agent evals: each task several times, graded on the result.

uv run python -m evals.run                 # stock desk, real agents, about 15 Claude calls
uv run python -m evals.run --desk options  # the options desk's agents
uv run python -m evals.run --dry-run       # stand-in agents, no Claude calls
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from evalkit import load_tasks, run_suite

from trading.core.paths import Paths
from trading.core.rounds import update_readme

DESKS = [p.parent.name for p in sorted(Path(__file__).parent.glob("*/checks.py"))]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--desk", choices=DESKS, default="stocks")
    parser.add_argument("--trials", type=int, default=None, help="override each task's trials")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--daily-cap", type=int, default=40)
    parser.add_argument("--only", default=None, help="run tasks whose id contains this text")
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args(argv)

    desk = importlib.import_module(f"evals.{args.desk}.checks")
    paths = Paths(desk=args.desk)
    tasks = load_tasks(f"evals/{args.desk}/tasks")
    if args.only:
        tasks = [t for t in tasks if args.only in t.id]

    if args.dry_run:
        propose, review = desk.dry_run_agents()
    else:
        propose, review, _ = desk.real_agents(args.daily_cap, paths)

    def show(trial):
        mark = "pass" if trial.passed else "FAIL"
        print(f"{mark}  {trial.task_id} #{trial.trial}  {trial.detail}")

    report = run_suite(
        tasks, desk.make_runner(propose, review), desk.CHECKS, trials=args.trials, on_trial=show
    )
    table = report.to_markdown()
    print("\n" + table)
    if not args.dry_run:
        report.write_jsonl(str(paths.runs / "evals.jsonl"))
    if args.update_readme:
        mark = "evals" if args.desk == "stocks" else f"{args.desk}-evals"
        update_readme(table, f"<!-- {mark}:start -->", f"<!-- {mark}:end -->")
    return 0


if __name__ == "__main__":
    sys.exit(main())
