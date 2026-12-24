import random

import pytest

from trading.core.evolve import MIX, Idea, Pool, Step, luckiest


def pool(**options):
    # An idea's content is a number here; two ideas are nearly the same within 0.01.
    options = {
        "groups": ["a", "b"],
        "same": lambda x, y: abs(x.content - y.content) < 0.01,
    } | options
    return Pool(rng=random.Random(1), **options)


def idea(name, score, group="a", **extra):
    return Idea(name, group, score, content=extra.pop("content", score), **extra)


def test_a_full_group_keeps_its_best():
    p = pool(size=3)
    for i, score in enumerate([1, 5, 3, 4, 2]):
        p.add(idea(f"i{i}", score))
    assert [i.score for i in p.kept["a"]] == [5, 4, 3]
    assert p.tries == 5 and p.kept["b"] == []


def test_an_idea_that_breaks_a_rule_ranks_below_one_that_does_not():
    p = pool(size=2)
    p.add(idea("broken", 9, ok=False))
    p.add(idea("fine", 1))
    assert [i.name for i in p.kept["a"]] == ["fine", "broken"]
    assert p.add(idea("fine_too", 0))[0] and [i.name for i in p.best(5)] == ["fine", "fine_too"]


def test_near_copies_leave_only_the_better_one_in_any_group():
    p = pool()
    p.add(idea("old", 1, content=7.0))
    kept, why = p.add(idea("worse_copy", 0.5, group="b", content=7.001))
    assert not kept and "old" in why
    kept, why = p.add(idea("better_copy", 2, group="b", content=7.001))
    assert kept and "old" in why
    assert p.kept["a"] == [] and [i.name for i in p.kept["b"]] == ["better_copy"]


def test_the_mix_of_steps_and_turns():
    p = pool(groups=["a"])
    for i in range(4):
        p.add(idea(f"i{i}", i))
    kinds = [p.next_step().kind for _ in range(8)]
    assert sorted(kinds) == sorted(MIX)
    p = pool()
    assert [p.next_step().group for _ in range(4)] == ["a", "b", "a", "b"]
    assert p.next_step().kind == "new"  # nothing to breed from yet


def test_better_parents_are_picked_more_often_but_not_always():
    p = pool(groups=["a"])
    for i in range(8):
        p.add(idea(f"i{i}", i))
    picks = [p._pick(p.kept["a"]).score for _ in range(400)]
    assert picks.count(7) > picks.count(3) > 0 and len(set(picks)) > 4


def test_failed_changes_are_remembered_for_their_parent():
    p = pool(size=1)
    p.add(idea("top", 5))
    p.add(idea("child", 4, parents=("top",), change="shorter window"))
    p.lost(Step("change", "a", (p.kept["a"][0],)), "crashed one")
    assert p.failed == {"top": ["shorter window", "crashed one"]} and p.tries == 3


def test_a_stuck_group_gets_fresh_ideas():
    p = pool(groups=["a"], size=4, stuck_after=3)
    for i in range(4):
        p.add(idea(f"i{i}", 10 + i))
    for i in range(3):
        p.add(idea(f"bad{i}", i))
    assert [i.score for i in p.kept["a"]] == [13, 12]
    assert [p.next_step().kind for _ in range(2)] == ["new", "new"]


def test_it_finds_a_hidden_number():
    """A toy with a known answer: get close to 42 by nudging and averaging."""
    rng = random.Random(3)
    p = Pool(groups=["a", "b"], same=lambda x, y: x.content == y.content, rng=rng)
    for n in range(300):
        step = p.next_step()
        if step.kind == "new":
            x = rng.uniform(0, 1000)
        elif step.kind == "change":
            x = step.parents[0].content + rng.gauss(0, 20)
        else:
            x = sum(i.content for i in step.parents) / 2
        p.add(Idea(f"n{n}", step.group, -abs(x - 42), content=x))
    assert abs(p.best(1)[0].content - 42) < 1


@pytest.mark.parametrize("tries", [10, 100, 1000])
def test_luckiest_matches_a_simulation(tries):
    rng = random.Random(0)
    best = [max(rng.gauss(0, 1) for _ in range(tries)) for _ in range(400)]
    assert luckiest(tries) == pytest.approx(sum(best) / len(best), abs=0.12)
