"""Keep the best ideas, breed new ones from them, and drop the worst.

This file knows nothing about trading, so other projects can use it. The caller scores ideas and
writes the new ones; the pool decides what to try next and what to keep:

- Ideas live in groups. Each group keeps its best few and breeds only within itself, so one style
  can't take over.
- To pick a parent, a few ideas are drawn at random and the best of them wins. Good ideas are
  picked more often, but not always the same one.
- An idea nearly the same as a better one is dropped, in whichever group that one is.
- A group with no new idea for a while loses its worst half, and fresh ideas take its place.
- Every try is counted, because the more ideas are tried, the better the luckiest one looks.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

# What each run of 8 tries is made of, in random order.
MIX = ("change",) * 5 + ("combine",) * 2 + ("new",)
EULER = 0.5772156649015329


@dataclass
class Idea:
    name: str
    group: str
    score: float  # higher is better
    ok: bool = True  # False: it breaks a rule, so it ranks below every idea that breaks none
    content: Any = None  # whatever the caller needs to breed from it
    parents: tuple[str, ...] = ()
    change: str = ""  # what was changed, in a few words

    @property
    def rank(self) -> tuple[bool, float]:
        return self.ok, self.score


@dataclass(frozen=True)
class Step:
    kind: str  # "new", "change" or "combine"
    group: str
    parents: tuple[Idea, ...] = ()


@dataclass
class Pool:
    groups: Sequence[str]
    same: Callable[[Idea, Idea], bool]  # whether two ideas are nearly the same
    rng: random.Random = field(default_factory=random.Random)
    size: int = 8  # ideas a group keeps
    draws: int = 3  # ideas drawn when picking a parent
    stuck_after: int = 20  # tries with nothing new kept before a group is refreshed
    mix: Sequence[str] = MIX  # what a run of tries is made of
    tries: int = 0
    kept: dict[str, list[Idea]] = field(default_factory=dict)
    failed: dict[str, list[str]] = field(default_factory=dict)  # parent: changes that didn't help
    _misses: dict[str, int] = field(default_factory=dict)
    _fresh: dict[str, int] = field(default_factory=dict)  # new ideas a refreshed group still needs
    _queue: list[str] = field(default_factory=list)
    _turn: int = 0

    def __post_init__(self):
        for group in self.groups:
            self.kept.setdefault(group, [])

    def next_step(self, turn: int | None = None) -> Step:
        """What to try next. Groups take turns; `turn` says whose it is, for a pool that is built
        again for each try."""
        if turn is not None:
            self._turn = turn
        group = self.groups[self._turn % len(self.groups)]
        self._turn += 1
        if self._fresh.get(group):
            self._fresh[group] -= 1
            return Step("new", group)
        if not self._queue:
            self._queue = self.rng.sample(self.mix, len(self.mix))
        kind, ideas = self._queue.pop(), self.kept[group]
        if kind == "new" or not ideas:
            return Step("new", group)
        first = self._pick(ideas)
        others = [i for i in ideas if i is not first]
        if kind == "combine" and others:
            return Step("combine", group, (first, self._pick(others)))
        return Step("change", group, (first,))

    def _pick(self, ideas: list[Idea]) -> Idea:
        return max(self.rng.sample(ideas, min(self.draws, len(ideas))), key=lambda i: i.rank)

    def add(self, idea: Idea) -> tuple[bool, str]:
        """Count a scored idea, and keep it if it's good enough. Returns (kept, why)."""
        self.tries += 1
        group = self.kept[idea.group]
        twins = [i for ideas in self.kept.values() for i in ideas if self.same(idea, i)]
        better = [i for i in twins if i.rank >= idea.rank]
        if better:
            return self._miss(idea, f"nearly the same as {better[0].name}, which scores better")
        room = len(group) - sum(i in twins for i in group) < self.size
        if not room and min(group, key=lambda i: i.rank).rank >= idea.rank:
            return self._miss(idea, "no better than the weakest idea in its group")
        for ideas in self.kept.values():
            ideas[:] = [i for i in ideas if i not in twins]
        group.append(idea)
        group.sort(key=lambda i: i.rank, reverse=True)
        del group[self.size :]
        self._misses[idea.group] = 0
        return True, f"replaced {', '.join(i.name for i in twins)}" if twins else "joined"

    def lost(self, step: Step, change: str = "") -> None:
        """Count a try that gave nothing to score, such as code that crashed."""
        self.failed_try(step.group, [p.name for p in step.parents], change)

    def failed_try(self, group: str, parents: Sequence[str], change: str = "") -> None:
        """The same, when only the parents' names are known."""
        self.tries += 1
        self._missed(group, parents, change)

    def _miss(self, idea: Idea, why: str) -> tuple[bool, str]:
        self._missed(idea.group, idea.parents, idea.change)
        return False, why

    def _missed(self, group: str, parents: Sequence[str], change: str) -> None:
        if change and len(parents) == 1:
            self.failed.setdefault(parents[0], []).append(change)
        self._misses[group] = self._misses.get(group, 0) + 1
        if self._misses[group] >= self.stuck_after:
            ideas = self.kept[group]
            self._fresh[group] = len(ideas) // 2
            del ideas[len(ideas) - len(ideas) // 2 :]
            self._misses[group] = 0

    def best(self, n: int) -> list[Idea]:
        everything = [i for ideas in self.kept.values() for i in ideas]
        return sorted(everything, key=lambda i: i.rank, reverse=True)[:n]


def luckiest(tries: int) -> float:
    """How far above average the best of this many useless ideas lands, in standard deviations.
    The estimate is from Bailey and Lopez de Prado, "The Deflated Sharpe Ratio" (2014)."""
    if tries < 2:
        return 0.0
    z = NormalDist().inv_cdf
    return (1 - EULER) * z(1 - 1 / tries) + EULER * z(1 - 1 / (tries * 2.718281828459045))
