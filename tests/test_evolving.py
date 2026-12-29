import json
import random

import pandas as pd
import pytest

from trading.core import breeder, pipeline, strategist
from trading.core.paths import Paths, append_jsonl, read_jsonl
from trading.core.practice import PRACTICE_END
from trading.stocks import evolve_trial, evolving, run_round, wild
from trading.stocks.engine.data import synthetic_universe

BARS = synthetic_universe(("AAA", "BBB", "SPY"), n=1700)
SECRET = {"total_return": 0.7771, "sharpe": 7.7772, "max_drawdown": 0.7773, "trades": 7774}


def code(n, sign=">"):
    return (
        "def generate_signals(bars):\n"
        f"    mean = bars['close'].rolling({n}).mean()\n"
        f"    return (bars['close'] {sign} mean).astype(float)\n"
    )


def add(paths, name, source, stage="bar", family="trend_following", **extra):
    record = {
        "ts": "2026-12-29T00:00:00+00:00",
        "name": name,
        "thesis": f"idea {name}",
        "approved": False,
        "stage": stage,
        "reason": stage,
        "notes": "held-out Sharpe 7.7772",
        "family": family,
        "train": {"sharpe": 1.0},
        "holdout": SECRET,
        **extra,
    }
    append_jsonl(paths.rounds, record)
    append_jsonl(paths.rejections, record)
    paths.candidates.mkdir(parents=True, exist_ok=True)
    (paths.candidates / f"{name}.py").write_text(source)


@pytest.fixture
def agents(tmp_path, monkeypatch):
    """The real pipeline with every Claude call recorded and answered by a stand-in."""
    asked = []

    class Result:
        cost_usd = 0.01

        def __init__(self, data):
            self.data = data

    def call(prompt, **options):
        asked.append((options["label"], prompt))
        n = len(asked)
        data = {"name": f"idea_{n}", "thesis": "t", "code": code(5 + 9 * n, "<>"[n % 2])}
        return Result({**data, "wish": "weather", "change": "longer window", "drafts": []})

    for module in (strategist, wild, breeder):
        monkeypatch.setattr(module, "_call", call)
    paths = Paths(tmp_path)
    propose, _, _ = run_round.make_agents(False, 40, None, paths, BARS)
    _, review = run_round.dry_run_agents()

    def go():
        return pipeline.run_round(
            evolving_desk(), BARS, propose=propose, review=review, paths=paths
        )

    return paths, asked, go


def evolving_desk():
    from trading.stocks.desk import DESK

    return DESK


def test_half_are_new_and_half_evolve_from_the_best(agents):
    paths, asked, go = agents
    records = [go() for _ in range(5)]
    how = [r.how for r in records]
    assert how == ["new", "evolved", "new", "evolved", "new"]
    assert [label for label, _ in asked[::2]] == ["strategist_wild"] * 3
    assert all(label in {"strategist_change", "strategist_combine"} for label, _ in asked[1::2])
    saved = read_jsonl(paths.rounds)
    assert saved[0]["family"] == "wild" and saved[0]["wish"] == "weather"
    assert saved[1]["parents"] == ["idea_1"] and saved[1]["change"] == "longer window"
    assert saved[1]["family"] == "wild"  # an evolved idea stays the kind its parent was
    assert "parents" not in saved[0]


def test_a_night_starts_with_the_kind_that_is_behind(tmp_path):
    paths = Paths(tmp_path)
    assert not pipeline.evolve_next(paths)
    add(paths, "a", code(5), how="new")
    assert pipeline.evolve_next(paths)
    add(paths, "b", code(6), how="evolved")
    assert not pipeline.evolve_next(paths)


def test_neither_half_is_told_a_score_from_the_unseen_months(agents):
    paths, asked, go = agents
    add(paths, "old_one", code(20))
    add(paths, "older_one", code(60, "<"), family="dip_buying")
    add(paths, "crashed", "oops", stage="sandbox", notes="NameError: name 'pd'")
    for _ in range(4):
        go()
    for label, prompt in asked:
        assert "777" not in prompt, label
        assert "check year" not in prompt and "exam" not in prompt


def test_parents_are_chosen_on_the_practice_years_only(tmp_path, monkeypatch):
    paths = Paths(tmp_path)
    for n in (10, 40, 90):
        add(paths, f"ma_{n}", code(n))
    shown, real = [], evolve_trial.DESK.evaluate

    def spy(source, bars):
        shown.append(max(df.index[-1] for df in bars.values()))
        return real(source, bars)

    monkeypatch.setattr(evolve_trial.DESK, "evaluate", spy)
    evolver = evolving.Evolver(BARS, paths)
    pool, step = evolver.next_step()
    assert max(shown) <= pd.Timestamp(PRACTICE_END) < BARS["AAA"].index[-1]
    assert step.group == "trends" and step.kind in {"change", "combine"}
    assert len(shown) == 3
    evolving.Evolver(BARS, paths).pool()
    assert len(shown) == 3  # saved scores are used again


def test_groups_take_turns_and_crashes_are_remembered(tmp_path):
    paths = Paths(tmp_path)
    add(paths, "trend", code(50))
    add(paths, "dip", code(5, "<"), family="dip_buying")
    evolver = evolving.Evolver(BARS, paths)
    assert evolver.next_step()[1].group == "dips"
    add(paths, "x", "oops", "sandbox", how="evolved", parents=["trend"], change="shorter window")
    pool, step = evolver.next_step()
    assert step.group == "trends" and pool.failed == {"trend": ["shorter window"]}


def test_nothing_to_evolve_from_means_a_new_idea(agents):
    paths, asked, go = agents
    add(paths, "a", "oops", "static", how="new")
    assert pipeline.evolve_next(paths)
    assert go().how == "new" and asked[0][0] == "strategist_wild"


def test_a_problem_with_the_pool_costs_no_night(agents, monkeypatch, capsys):
    paths, asked, go = agents
    add(paths, "a", code(20), how="new")
    monkeypatch.setattr(evolving.Evolver, "pool", lambda self: 1 / 0)
    assert go().how == "new" and "division by zero" in capsys.readouterr().out


def test_the_trials_best_ideas_join_the_pool(tmp_path):
    side = Paths(tmp_path / "trial/pair_2/evolving")
    side.approved.mkdir(parents=True)
    for n, score in ((30, 0.5), (80, -0.5)):
        practice = {"score": score, "broken": []}
        row = {"name": f"t{n}", "thesis": "buy the dip", "family": "", "group": "trends"}
        append_jsonl(side.rounds, {**row, "practice": practice})
        (side.approved / f"t{n}.py").write_text(code(n))
    evolver = evolving.Evolver(BARS, Paths(tmp_path))
    assert evolving.import_trial(evolver, tmp_path / "trial") == 2
    assert evolving.import_trial(evolver, tmp_path / "trial") == 0  # only once
    kept = [i.name for i in evolver.pool().kept["trends"]]
    assert kept and set(kept) <= {"t30_trial2", "t80_trial2"}
    assert {evolving.group_of(r["family"]) for r in evolver.tried()} == {"trends"}


def test_the_wild_prompt_bans_what_is_known_and_starts_somewhere_new():
    history = ["rsi2_pullback_uptrend (approved): buy dips"]
    rejections = [
        {"name": "x", "stage": "sandbox", "reason": "sandbox", "notes": "NameError"},
        {"name": "y", "stage": "failed the final test", "reason": "the final test"},
    ]
    prompts = [
        wild.build_prompt(rejections, ["AAA"], history=history, rng=random.Random(n))
        for n in range(30)
    ]
    assert all(k in prompts[0] for k in wild.KNOWN) and history[0] in prompts[0]
    assert "NameError" in prompts[0] and '"y"' not in prompts[0]
    openings = {p.split("How to get there")[0] for p in prompts}
    assert len(openings) == 30
    assert prompts[0] == wild.build_prompt(
        rejections, ["AAA"], history=history, rng=random.Random(0)
    )
    assert json.dumps(wild.schema())
