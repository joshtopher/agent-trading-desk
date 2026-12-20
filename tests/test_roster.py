from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from trading.live.allocator import allocate
from trading.live.recheck import Check, load_state
from trading.live.roster import GRANDFATHERED, update_roster
from trading.pipeline import Paths

DAY1 = datetime(2026, 12, 21, 21, 30, tzinfo=UTC)


@pytest.fixture
def paths(tmp_path):
    p = Paths(tmp_path)
    p.approved.mkdir(parents=True)
    p.benched.mkdir(parents=True)
    return p


def _check(paths, name, sharpe, status="live", passed=True):
    folder = paths.approved if status == "live" else paths.benched
    (folder / f"{name}.py").write_text("")
    return Check(
        name, passed, "passed" if passed else "bar", holdout={"sharpe": sharpe}, status=status
    )


def test_existing_strategies_skip_probation(paths):
    checks = [_check(paths, "a", 1.0), _check(paths, "b", 0.5)]
    roster = update_roster(checks, paths, cap=8, now=DAY1)
    assert roster.live == ["a", "b"] and roster.probation == {}
    assert load_state(paths)["joined"] == {"a": GRANDFATHERED, "b": GRANDFATHERED}


def test_strategies_that_fill_the_roster_skip_probation(paths):
    update_roster([_check(paths, "a", 1.0)], paths, cap=3, now=DAY1)
    checks = [_check(paths, "a", 1.0), _check(paths, "b", 0.5), _check(paths, "c", 0.4)]
    roster = update_roster(checks, paths, cap=3, now=DAY1 + timedelta(days=1))
    assert roster.live == ["a", "b", "c"] and roster.probation == {}


def test_newcomer_after_the_roster_was_full_gets_probation(paths):
    update_roster([_check(paths, "a", 1.0)], paths, cap=2, now=DAY1)
    update_roster([_check(paths, "a", 1.0), _check(paths, "b", 0.5)], paths, cap=2, now=DAY1)
    checks = [_check(paths, "a", 1.0), _check(paths, "b", 0.5), _check(paths, "new", 2.0)]
    roster = update_roster(checks, paths, cap=2, now=DAY1 + timedelta(days=1))
    assert roster.live == ["a", "new"] and roster.probation == {"new": "2027-01-05"}
    later = update_roster(checks[::2], paths, cap=2, now=DAY1 + timedelta(days=15))
    assert later.probation == {}


def test_over_the_cap_benches_the_weakest(paths):
    update_roster([_check(paths, "a", 1.0), _check(paths, "b", 0.2)], paths, cap=2, now=DAY1)
    checks = [_check(paths, "a", 1.0), _check(paths, "b", 0.2), _check(paths, "new", 0.8)]
    roster = update_roster(checks, paths, cap=2, now=DAY1)
    assert roster.live == ["a", "new"] and roster.bench == ["b"]
    assert (paths.benched / "b.py").exists() and not (paths.approved / "b.py").exists()
    assert checks[1].status == "bench"
    assert "roster full" in load_state(paths)["bench"]["b"]["reason"]


def test_weak_newcomer_goes_straight_to_the_bench(paths):
    update_roster([_check(paths, "a", 1.0), _check(paths, "b", 0.9)], paths, cap=2, now=DAY1)
    checks = [_check(paths, "a", 1.0), _check(paths, "b", 0.9), _check(paths, "new", 0.1)]
    roster = update_roster(checks, paths, cap=2, now=DAY1)
    assert roster.bench == ["new"]


def test_best_passing_benched_strategy_fills_an_open_slot(paths):
    checks = [
        _check(paths, "a", 1.0),
        _check(paths, "good", 0.7, status="bench"),
        _check(paths, "better_but_failing", 0.9, status="bench", passed=False),
    ]
    roster = update_roster(checks, paths, cap=2, now=DAY1)
    assert roster.live == ["a", "good"] and roster.bench == ["better_but_failing"]
    assert (paths.approved / "good.py").exists()
    assert "good" not in roster.probation  # the roster was never full yet


def _returns(seed, mean, n=100):
    return pd.Series(np.random.default_rng(seed).normal(mean, 0.01, n))


def test_probation_gets_exactly_the_small_weight():
    rets = {"win": _returns(1, 0.003), "steady": _returns(2, 0.0), "trial": _returns(3, 0.01)}
    a = allocate(rets, max_weight=0.4, min_weight=0.1, probation={"trial"})
    assert a.weights["trial"] == pytest.approx(0.03)
    assert a.weights["win"] == pytest.approx(0.4)
    assert a.weights["steady"] >= 0.1
    assert a.details["trial"]["probation"] is True


def test_full_roster_leaves_room_for_the_allocator():
    rets = {f"s{i}": _returns(i, 0.001 * i) for i in range(8)}
    a = allocate(rets, max_weight=0.4, min_weight=0.1)
    assert all(w >= 0.1 - 1e-9 for w in a.weights.values())
    assert sum(a.weights.values()) == pytest.approx(1.0)
