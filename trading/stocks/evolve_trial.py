"""A fair race between two ways of finding strategies: evolving the best ideas, and today's way
of writing new ones from scratch. It trades nothing and changes nothing the nightly run uses.

One pair:

1. Claude writes the same first ideas for both sides.
2. Each side gets the same number of Claude calls. Fixing code that crashed counts as a call.
3. Each side's best ideas on the practice years are scored once on the check year.

uv run python -m trading.stocks.evolve_trial --pair 1                       # the real thing
uv run python -m trading.stocks.evolve_trial --pair 1 --dry-run --synthetic # no Claude or prices
uv run python -m trading.stocks.evolve_trial --summary                      # who won each pair
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from agentcall import AgentCallError, DailyCapExceeded

from trading.core import breeder, duplicates, metrics, pipeline, strategist
from trading.core.evolve import Idea, Pool, Step
from trading.core.paths import Paths, append_jsonl, read_jsonl
from trading.core.practice import CHECK_END, PRACTICE_END, Practice, beats_luck, in_step, judge
from trading.stocks.desk import DESK
from trading.stocks.engine import backtest
from trading.stocks.engine.data import DEFAULT_SYMBOLS, load_bars, synthetic_universe
from trading.stocks.strategies.baselines import buy_and_hold
from trading.stocks.strategist import BRIEF

OUT = Path("runs/stocks/evolve")
FIRST_IDEAS = 10
CALLS = 50
TOP = 5
GROUPS = {
    "dips": ("dip_buying",),
    "trends": (
        "trend_following",
        "breakout",
        "time_series_momentum",
        "cross_sectional_momentum",
        "relative_strength",
    ),
    "market_and_calendar": ("market_regime", "volatility", "calendar"),
    "outside_data": ("alternative_data", "volume", "other"),
}
TRIAL_BRIEF = dataclasses.replace(BRIEF, bar=breeder.PRACTICE_BAR)
WAIT_S, LONGEST_WAIT_S = 600, 4 * 3600  # how long to sit out the plan's usage limit


# ---------- Claude, or a stand-in ----------


class Writer:
    """Every Claude call in the trial goes through here, so each side's calls can be counted."""

    def __init__(self, cost_log: Path, model: str | None = None, sleep=time.sleep):
        self.options = {"cost_log": str(cost_log), "daily_cap": None, "model": model}
        self.calls = 0
        self._sleep = sleep

    def _patiently(self, call):
        """Claude can be unavailable for a while, such as when the plan's limit is reached. Wait,
        so a pair that's halfway isn't lost."""
        waited = 0
        while True:
            try:
                result = call()
                self.calls += 1
                return result
            except DailyCapExceeded:
                raise
            except AgentCallError as exc:
                if waited >= LONGEST_WAIT_S:
                    raise
                print(f"Claude isn't answering, trying again in 10 minutes. {exc}", flush=True)
                self._sleep(WAIT_S)
                waited += WAIT_S

    def new(self, families: tuple[str, ...], paths: Paths, symbols: list[str]):
        """A new idea from scratch, exactly as the nightly run asks for one."""
        counts, blocked = pipeline.family_counts(paths)
        allowed = {f: BRIEF.families[f] for f in families}
        brief = dataclasses.replace(TRIAL_BRIEF, families=allowed)
        if set(blocked) >= set(families):
            blocked = []  # a group with one family can't rest it
        return self._patiently(
            lambda: strategist.propose(
                brief,
                pipeline.leaderboard(paths),
                pipeline.recent_rejections(paths),
                symbols,
                history=pipeline.idea_history(paths),
                family_counts=counts,
                blocked_families=blocked,
                signal_columns=DESK.signal_columns(Path(".")),
                **self.options,
            )
        )

    def breed(self, step: Step, pool: Pool) -> breeder.Bred:
        told = [breeder.describe(p.name, *p.content) for p in step.parents]
        if step.kind == "change":
            failed = pool.failed.get(step.parents[0].name, [])
            prompt = breeder.change_prompt(TRIAL_BRIEF, told[0], failed)
        else:
            prompt = breeder.combine_prompt(TRIAL_BRIEF, *told)
        label = f"strategist_{step.kind}"
        return self._patiently(lambda: breeder.breed(TRIAL_BRIEF, prompt, label, **self.options))

    def fix(self, name: str, thesis: str, code: str, error: str) -> tuple[str, float | None]:
        return self._patiently(
            lambda: strategist.fix(TRIAL_BRIEF, name, thesis, code, error, **self.options)
        )


class DryWriter(Writer):
    """Made-up ideas from a few templates, so the whole trial can run without Claude."""

    def __init__(self, seed: int = 0):
        super().__init__(Path("/dev/null"))
        self.rng = random.Random(seed)

    def _code(self) -> str:
        n, sign = self.rng.randint(3, 60), self.rng.choice("<>")
        return (
            "def generate_signals(bars):\n"
            f"    mean = bars['close'].rolling({n}).mean()\n"
            f"    return (bars['close'] {sign} mean).astype(float)\n"
        )

    def new(self, families, paths, symbols):
        self.calls += 1
        code = self._code() if self.calls % 7 else "def generate_signals(bars):\n    return oops\n"
        family = self.rng.choice(families)
        return strategist.Proposal("dry_idea", "A made-up idea.", code, 0.0, family)

    def breed(self, step, pool):
        self.calls += 1
        return breeder.Bred("dry_bred", "A made-up idea.", "other window", self._code(), 0.0)

    def fix(self, name, thesis, code, error):
        self.calls += 1
        return self._code(), 0.0


# ---------- testing one idea ----------


@dataclasses.dataclass
class Tested:
    stage: str  # "passed", or the safety check that stopped it
    error: str = ""
    result: Practice | None = None
    totals: dict = dataclasses.field(default_factory=dict)
    positions: dict = dataclasses.field(default_factory=dict, repr=False)


def _hold(bars) -> pd.Series:
    held = {s: buy_and_hold.generate_signals(df) for s, df in bars.items()}
    return backtest.daily_returns(held, bars)[0]


def score_idea(code: str, bars: dict[str, pd.DataFrame], hold: pd.Series) -> Tested:
    evaluation = DESK.evaluate(code, bars)
    if not evaluation.ok:
        detail = "; ".join(evaluation.violations) or evaluation.error
        return Tested(evaluation.stage, detail)
    gains, costs, positions = backtest.gains_and_costs(evaluation.positions, bars)
    result = judge(gains - costs, gains - 2 * costs, positions, hold)
    r = gains - costs
    equity = pd.concat([pd.Series([1.0]), (1 + r).cumprod()], ignore_index=True)
    totals = metrics.BacktestResult(
        metrics.total_return(equity),
        metrics.sharpe(r),
        metrics.max_drawdown(equity),
        metrics.count_trades(positions),
        len(r),
    )
    return Tested("passed", "", result, totals.as_dict(), evaluation.positions)


# ---------- one side of a pair ----------


class Side:
    """One way of finding ideas, with its own log in the same format as the nightly run's."""

    def __init__(self, name: str, folder: Path, writer: Writer, bars, hold):
        self.name, self.writer, self.bars, self.hold = name, writer, bars, hold
        self.paths = Paths(folder)
        self.paths.approved.mkdir(parents=True, exist_ok=True)
        self.paths.candidates.mkdir(parents=True, exist_ok=True)
        self.returns: dict[str, pd.Series] = {}
        self.prints: dict[str, duplicates.Fingerprint] = {}

    def try_idea(
        self, idea, *, kind, group, calls_left, parents=(), copies=False, blocked=()
    ) -> dict:
        """Test an idea, with one fix if it crashes and a call is left, and log it. As in the
        nightly run, new ideas can't copy an earlier one (`copies`) or use a `blocked` family."""
        name = pipeline._unique_name(idea.name, self.paths)
        code, cost, fixed = idea.code, idea.cost_usd or 0.0, False
        if getattr(idea, "family", "") in blocked:
            tested = Tested("overused_family", f"{idea.family} was used too much lately")
        else:
            tested = score_idea(code, self.bars, self.hold)
        if tested.stage in {"sandbox", "contract"} and calls_left > 0:
            code, more = self.writer.fix(name, idea.thesis, code, tested.error)
            cost, fixed = cost + (more or 0.0), True
            tested = score_idea(code, self.bars, self.hold)
        stage, notes = tested.stage, tested.error
        if copies and tested.result:
            fp = duplicates.fingerprint(tested.positions, self.hold.index)
            match = duplicates.find_duplicate(fp, self.prints)
            self.prints[name] = fp
            if match:
                stage, notes = "duplicate", f"trades like {match[0]}: {match[1]}"
        if stage == "passed" and tested.result.broken:
            stage, notes = "training", "; ".join(tested.result.broken)
        kept = stage == "passed"
        folder = self.paths.approved if kept else self.paths.candidates
        (folder / f"{name}.py").write_text(code, encoding="utf-8")
        record = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "side": self.name,
            "name": name,
            "thesis": idea.thesis,
            "family": getattr(idea, "family", "") or "",
            "kind": kind,
            "group": group,
            "parents": list(parents),
            "change": getattr(idea, "change", ""),
            "approved": kept,
            "stage": "review" if kept else stage,
            "reason": "" if kept else stage,
            "notes": notes[-600:],
            "train": tested.totals,
            "practice": tested.result.as_dict() if tested.result and stage != "duplicate" else None,
            "fixed": fixed,
            "cost_usd": cost,
        }
        append_jsonl(self.paths.rounds, record)
        if not kept:
            append_jsonl(self.paths.rejections, record)
        if record["practice"]:
            self.returns[name] = tested.result.returns
        score = f"score {record['practice']['score']:.2f}" if record["practice"] else ""
        print(f"[{self.name}] {kind} {name}: {'keeps' if kept else stage} {score}", flush=True)
        return record

    def code(self, name: str) -> str:
        for folder in (self.paths.approved, self.paths.candidates):
            if (folder / f"{name}.py").exists():
                return (folder / f"{name}.py").read_text(encoding="utf-8")
        raise FileNotFoundError(name)

    def top(self, n: int = TOP) -> list[dict]:
        """The best ideas on the practice years, leaving out near copies of better ones."""
        scored = [r for r in read_jsonl(self.paths.rounds) if r["practice"]]
        scored.sort(key=lambda r: (not r["practice"]["broken"], r["practice"]["score"]))
        out: list[dict] = []
        for r in reversed(scored):
            mine = self.returns[r["name"]]
            if not any(in_step(mine, self.returns[o["name"]]) for o in out):
                out.append(r)
        return out[:n]


def group_of(family: str) -> str:
    return next((g for g, families in GROUPS.items() if family in families), "outside_data")


def first_ideas(side: Side, n: int) -> None:
    """The ideas both sides start from: the groups take turns."""
    groups = list(GROUPS)
    start = side.writer.calls
    while (used := side.writer.calls - start) < n:
        group = groups[len(read_jsonl(side.paths.rounds)) % len(groups)]
        idea = side.writer.new(GROUPS[group], side.paths, sorted(side.bars))
        side.try_idea(idea, kind="first", group=group, calls_left=n - used - 1, copies=True)


def todays_way(side: Side, calls: int) -> None:
    start = side.writer.calls
    everything = tuple(BRIEF.families)
    while (used := side.writer.calls - start) < calls:
        blocked = pipeline.family_counts(side.paths)[1]
        idea = side.writer.new(everything, side.paths, sorted(side.bars))
        side.try_idea(
            idea,
            kind="new",
            group=group_of(idea.family),
            calls_left=calls - used - 1,
            copies=True,
            blocked=blocked,
        )


def evolve(side: Side, calls: int, rng: random.Random) -> Pool:
    pool = Pool(
        groups=list(GROUPS),
        same=lambda a, b: in_step(side.returns[a.name], side.returns[b.name]),
        rng=rng,
    )

    def keep(record: dict, step: Step) -> None:
        practice = record["practice"]
        if not practice:
            pool.lost(step, record["change"])
            return
        content = (side.code(record["name"]), practice)
        parents = tuple(record["parents"])
        pool.add(
            Idea(
                record["name"],
                step.group,
                practice["score"],
                not practice["broken"],
                content,
                parents,
                record["change"],
            )
        )

    for record in read_jsonl(side.paths.rounds):
        keep(record, Step("new", record["group"]))
    start = side.writer.calls
    while (used := side.writer.calls - start) < calls:
        step = pool.next_step()
        if step.kind == "new":
            idea = side.writer.new(GROUPS[step.group], side.paths, sorted(side.bars))
        else:
            idea = side.writer.breed(step, pool)
        parents = [p.name for p in step.parents]
        left = calls - used - 1
        record = side.try_idea(
            idea, kind=step.kind, group=step.group, calls_left=left, parents=parents
        )
        keep(record, step)
    return pool


# ---------- a pair, and the result ----------


def check_year(side: Side, bars: dict[str, pd.DataFrame]) -> list[dict]:
    """The side's best ideas on the check year: each one's Sharpe minus buy and hold's."""
    hold = _hold(bars)
    year = hold.index[hold.index > PRACTICE_END]
    tries = len(read_jsonl(side.paths.rounds))
    out = []
    for r in side.top():
        evaluation = DESK.evaluate(side.code(r["name"]), bars)
        if not evaluation.ok:
            out.append({"name": r["name"], "practice": r["practice"]["score"], "check": None})
            continue
        returns = backtest.daily_returns(evaluation.positions, bars)[0]
        lead = metrics.sharpe(returns[year]) - metrics.sharpe(hold[year])
        out.append(
            {
                "name": r["name"],
                "practice": round(r["practice"]["score"], 3),
                "check": round(lead, 3),
                "gain": round(float((1 + returns[year]).prod() - 1), 4),
                "rules_ok": not r["practice"]["broken"],
                "beats_luck": beats_luck(judged(r), tries),
            }
        )
    return out


def judged(record: dict) -> Practice:
    return Practice(**record["practice"])


def cut(bars: dict[str, pd.DataFrame], end: str) -> dict[str, pd.DataFrame]:
    return {s: df[df.index <= end] for s, df in bars.items()}


def run_pair(pair: int, bars, writer: Writer, *, first: int, calls: int, out: Path) -> dict:
    folder = out / f"pair_{pair}"
    if folder.exists():
        shutil.rmtree(folder)
    # Nothing after the practice years reaches a strategy or Claude until both sides are done.
    early = cut(bars, PRACTICE_END)
    hold = _hold(early)
    today = Side("today", folder / "today", writer, early, hold)
    first_ideas(today, first)
    shutil.copytree(folder / "today", folder / "evolving")
    evolving = Side("evolving", folder / "evolving", writer, early, hold)
    evolving.returns = dict(today.returns)

    sides = {"evolving": lambda: evolve(evolving, calls, random.Random(pair))}
    sides["today"] = lambda: todays_way(today, calls)
    # Take turns going first, so a change in Claude or the time of day doesn't favor one side.
    for name in sorted(sides, reverse=pair % 2 == 0):
        sides[name]()

    until_check = cut(bars, CHECK_END)
    result = {"pair": pair, "ts": datetime.now(UTC).isoformat(timespec="seconds")}
    result["calls"] = {"first ideas": first, "each side": calls, "all": writer.calls}
    for side in (evolving, today):
        rounds = read_jsonl(side.paths.rounds)
        best = check_year(side, until_check)
        checked = [b["check"] for b in best if b["check"] is not None]
        result[side.name] = {
            "tries": len(rounds),
            "keep_the_rules": sum(r["approved"] for r in rounds),
            "best_practice_score": max((b["practice"] for b in best), default=None),
            "check_average": round(sum(checked) / len(checked), 3) if checked else None,
            "best": best,
        }
    scores = {s: result[s]["check_average"] for s in ("evolving", "today")}
    known = {s: v for s, v in scores.items() if v is not None}
    result["winner"] = max(known, key=known.get) if len(set(known.values())) > 1 else "tie"
    (folder / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def summary(out: Path) -> str:
    """Who won each pair, and what the plan says to do."""
    results = [json.loads(f.read_text("utf-8")) for f in sorted(out.glob("pair_*/result.json"))]
    lines = ["Lead over buy and hold on the check year, average of each side's best 5 ideas:"]
    for r in results:
        sides = ", ".join(f"{s} {r[s]['check_average']}" for s in ("evolving", "today"))
        lines.append(f"Pair {r['pair']}: {sides}. Winner: {r['winner']}")
    wins, n = sum(r["winner"] == "evolving" for r in results), len(results)
    lines.append(f"Evolving won {wins} of {n}.")
    if n == 5:
        verdict = "switch" if wins == 5 else "run 5 more pairs" if wins == 4 else "keep today's way"
        lines.append(f"Decided in advance for this result: {verdict}.")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pair", type=int, default=1)
    parser.add_argument("--first", type=int, default=FIRST_IDEAS, help="calls for shared ideas")
    parser.add_argument("--calls", type=int, default=CALLS, help="Claude calls for each side")
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--dry-run", action="store_true", help="made-up ideas, no Claude calls")
    parser.add_argument("--synthetic", action="store_true", help="made-up prices")
    parser.add_argument("--summary", action="store_true", help="only print who won each pair")
    args = parser.parse_args(argv)
    if args.summary:
        print(summary(args.out))
        return 0
    if args.synthetic:
        bars = synthetic_universe(n=1700)
    else:
        bars = cut(load_bars(DEFAULT_SYMBOLS), CHECK_END)  # the exam months stay out
    log = args.out / f"pair_{args.pair}_costs.jsonl"
    writer = DryWriter(args.pair) if args.dry_run else Writer(log, args.model)
    result = run_pair(args.pair, bars, writer, first=args.first, calls=args.calls, out=args.out)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
