"""Half of the search: new ideas made from the best ones so far.

The pool holds every idea this desk has tried, plus the best ones from the evolving trial. They're
ranked on the practice years only (see trading/core/practice.py), so neither the choice of parents
nor what Claude is told depends on the check year or the final test.

uv run python -m trading.stocks.evolving --import-trial   # once: bring in the trial's best ideas
uv run python -m trading.stocks.evolving                  # score what's new, print the best
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from trading.core import breeder
from trading.core.evolve import Idea, Pool, Step
from trading.core.paths import Paths, append_jsonl, read_jsonl
from trading.core.pipeline import EARLY_STAGES, _code, family_of
from trading.core.practice import CHECK_END, PRACTICE_END, in_step
from trading.core.strategist import Proposal
from trading.stocks import evolve_trial
from trading.stocks.engine.data import DEFAULT_SYMBOLS, load_bars
from trading.stocks.evolve_trial import TRIAL_BRIEF, cut, score_idea
from trading.stocks.wild import FAMILY as WILD

GROUPS = {**evolve_trial.GROUPS, WILD: (WILD,)}
MIX = ("change",) * 5 + ("combine",) * 2  # the other half of the search writes the new ones
NEVER = 10**9
FROM_EACH_PAIR = 12


def group_of(family: str) -> str:
    return WILD if family == WILD else evolve_trial.group_of(family)


class Evolver:
    def __init__(self, bars: dict[str, pd.DataFrame], paths: Paths):
        self.bars, self.paths = bars, paths
        self.folder = paths.runs / "practice"
        self.imported = self.folder / "from_trial.jsonl"

    @cached_property
    def early(self) -> dict[str, pd.DataFrame]:
        return cut(self.bars, PRACTICE_END)

    @cached_property
    def hold(self) -> pd.Series:
        return evolve_trial._hold(self.early)

    # ---------- practice scores, saved so each idea is only run once ----------

    def score(self, name: str, code: str) -> tuple[dict | None, pd.Series | None]:
        """(practice results, daily gains) of one idea, or (None, None) if it doesn't run."""
        file = self.folder / f"{name}.npz"
        if not file.exists():
            result = score_idea(code, self.early, self.hold).result
            file.parent.mkdir(parents=True, exist_ok=True)
            buffer = io.BytesIO()
            np.savez_compressed(
                buffer,
                practice=json.dumps(result.as_dict() if result else None),
                days=self.hold.index.to_numpy().astype("datetime64[D]"),
                returns=(result.returns if result else self.hold * 0).to_numpy(np.float16),
            )
            file.write_bytes(buffer.getvalue())
        with np.load(file) as saved:
            practice = json.loads(str(saved["practice"]))
            if not practice:
                return None, None
            days = pd.DatetimeIndex(saved["days"])
            return practice, pd.Series(saved["returns"].astype(float), index=days)

    def tried(self) -> list[dict]:
        """Every idea to build on, oldest first: the trial's best, then this desk's own."""
        out = [{**r, "how": "trial"} for r in read_jsonl(self.imported)]
        for r in read_jsonl(self.paths.rounds):
            ran = r["stage"] not in EARLY_STAGES
            if ran or r.get("how") == "evolved":
                code = _code(r["name"], self.paths) if ran else ""
                out.append({**r, "code": code, "ran": ran and bool(code)})
        return out

    # ---------- what to try next ----------

    def pool(self) -> Pool:
        """The best ideas of each group, worked out again from the logs each time."""
        gains: dict[str, pd.Series] = {}
        pool = Pool(
            groups=list(GROUPS),
            same=lambda a, b: in_step(gains[a.name], gains[b.name]),
            mix=MIX,
            stuck_after=NEVER,  # brand new ideas come in every night anyway
        )
        for r in self.tried():
            group = r.get("group") or group_of(family_of(r))
            parents, change = tuple(r.get("parents") or ()), r.get("change", "")
            practice = None
            if r.get("ran", True):
                practice, returns = self.score(r["name"], r["code"])
            if not practice:
                pool.failed_try(group, parents, change)
                continue
            gains[r["name"]] = returns
            ok = not practice["broken"]
            content = (r["code"], practice, family_of(r))
            pool.add(Idea(r["name"], group, practice["score"], ok, content, parents, change))
        return pool

    def next_step(self) -> tuple[Pool, Step | None]:
        """The parents to breed from, or None when there's nothing to build on yet. Groups take
        turns from night to night."""
        pool = self.pool()
        pool.groups = [g for g in GROUPS if pool.kept[g]]
        if not pool.groups:
            return pool, None
        turn = sum(r.get("how") == "evolved" for r in read_jsonl(self.paths.rounds))
        pool.rng = random.Random(turn)
        return pool, pool.next_step(turn)

    def propose(self, **calls) -> Proposal | None:
        """Ask Claude to change one of the best ideas, or combine two."""
        pool, step = self.next_step()
        if step is None:
            return None
        told = [breeder.describe(p.name, *p.content[:2]) for p in step.parents]
        if step.kind == "change":
            failed = pool.failed.get(step.parents[0].name, [])
            prompt = breeder.change_prompt(TRIAL_BRIEF, told[0], failed)
        else:
            prompt = breeder.combine_prompt(TRIAL_BRIEF, *told)
        bred = breeder.breed(TRIAL_BRIEF, prompt, f"strategist_{step.kind}", **calls)
        names = [p.name for p in step.parents]
        print(f"Evolving {step.group}: {step.kind} {' + '.join(names)}")
        return Proposal(
            bred.name,
            bred.thesis,
            bred.code,
            bred.cost_usd,
            step.parents[0].content[2],
            how="evolved",
            parents=names,
            change=bred.change,
        )


def _family(r: dict) -> str:
    """The trial saved no family for ideas it bred, only their group."""
    if r["family"]:
        return r["family"]
    families, guess = GROUPS[r["group"]], family_of(r)
    return guess if guess in families else families[0]


def import_trial(evolver: Evolver, trial: Path = evolve_trial.OUT) -> int:
    """Copy the best ideas of the trial's evolving side, by their practice scores."""
    if evolver.imported.exists():
        return 0
    for folder in sorted(trial.glob("pair_*/evolving")):
        side, pair = Paths(folder), folder.parent.name.removeprefix("pair_")
        rounds = [r for r in read_jsonl(side.rounds) if r["practice"]]
        rounds.sort(key=lambda r: (not r["practice"]["broken"], r["practice"]["score"]))
        for r in rounds[-FROM_EACH_PAIR:]:
            append_jsonl(
                evolver.imported,
                {
                    "name": f"{r['name']}_trial{pair}",
                    "thesis": r["thesis"],
                    "family": _family(r),
                    "group": r["group"],
                    "code": _code(r["name"], side),
                },
            )
    return len(read_jsonl(evolver.imported))


_EVOLVER: Evolver | None = None


def _score_one(r: dict) -> None:
    _EVOLVER.score(r["name"], r["code"])


def main(argv=None) -> int:
    global _EVOLVER
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--import-trial", action="store_true")
    args = parser.parse_args(argv)
    _EVOLVER = evolver = Evolver(cut(load_bars(DEFAULT_SYMBOLS), CHECK_END), Paths())
    if args.import_trial:
        print(f"{import_trial(evolver)} ideas copied from the trial")
    _ = evolver.hold  # before the workers copy this process
    with ProcessPoolExecutor() as workers:
        list(workers.map(_score_one, [r for r in evolver.tried() if r.get("ran", True)]))
    pool = evolver.pool()
    for group, ideas in pool.kept.items():
        print(f"{group}:")
        for i in ideas:
            print(f"  {i.score:6.2f} {i.name}{'' if i.ok else ' (breaks a rule)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
