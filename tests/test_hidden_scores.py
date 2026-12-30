"""The strategist must never see how an idea scored on the unseen months, only whether it passed.
With the scores it could tune new ideas to the final test."""

import json
import re
from pathlib import Path

import pytest

from trading.core import pipeline, strategist
from trading.core.paths import Paths, append_jsonl
from trading.options.strategist import BRIEF as OPTIONS
from trading.stocks.strategist import BRIEF as STOCKS

ROOT = Path(__file__).resolve().parent.parent
BRIEFS = {"stocks": STOCKS, "options": OPTIONS}
SECRET = {"total_return": 0.7771, "sharpe": 7.7772, "max_drawdown": 0.7773, "trades": 7774}
TRAIN = {"total_return": 0.1111, "sharpe": 1.1112, "max_drawdown": 0.1113, "trades": 1114}


def prompt_for(brief, paths: Paths) -> str:
    """The whole prompt, built from the saved logs the way a round builds it."""
    counts, blocked = pipeline.family_counts(paths)
    return strategist.build_prompt(
        brief,
        pipeline.leaderboard(paths),
        pipeline.recent_rejections(paths),
        ["AAA"],
        history=pipeline.idea_history(paths),
        family_counts=counts,
        blocked_families=blocked,
    )


def add_idea(paths, name, stage, *, approved=False, folder=None, **fields):
    record = {
        "ts": "2026-12-24T00:00:00+00:00",
        "name": name,
        "thesis": f"idea {name}",
        "approved": approved,
        "stage": stage,
        "reason": "",
        "notes": "",
        "train": TRAIN,
        "holdout": SECRET,
        "baseline_holdout": {"sharpe": 7.7775},
        **fields,
    }
    append_jsonl(paths.rounds, record)
    if not approved:
        append_jsonl(paths.rejections, record)
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.py").write_text("")


@pytest.mark.parametrize("desk", BRIEFS)
def test_no_score_from_the_unseen_months_gets_through(tmp_path, desk):
    paths = Paths(tmp_path, desk=desk)
    add_idea(paths, "on_roster", "review", approved=True, folder=paths.approved, notes="got 7.7772")
    add_idea(paths, "on_bench", "review", approved=True, folder=paths.benched)
    add_idea(paths, "went_bad", "review", approved=True, folder=paths.retired)
    add_idea(
        paths, "too_weak", "bar", reason="no_edge", notes="held-out Sharpe 7.7772 is not above"
    )
    add_idea(
        paths,
        "lucky_once",
        "extra_year",
        reason="no_edge_before",
        notes="Sharpe 7.7772 on the year before",
        extra_year={"idea": SECRET, "baseline": SECRET},
    )
    add_idea(paths, "too_lucky", "review", reason="overfitting", notes="7.7772 on 7774 trades")
    add_idea(paths, "from_the_future", "some_new_check", reason="7.7771", notes="Sharpe 7.7772")
    add_idea(paths, "crashed", "sandbox", reason="sandbox", notes="NameError: name 'pd'")
    prompt = prompt_for(BRIEFS[desk], paths)

    assert "777" not in prompt and "held-out Sharpe 7" not in prompt
    # It still learns what happened, and gets the training results and code errors.
    for line in (
        "on_roster (approved)",
        "on_bench (approved)",  # not told apart: the best 8 are picked on the unseen months
        "went_bad (failed the final test)",
        "too_weak (failed the final test)",
        "lucky_once (failed the final test)",
        "too_lucky (turned down by the reviewer)",
        "crashed (rejected at sandbox)",
    ):
        assert line in prompt
    assert "1.1112" in prompt and "NameError" in prompt and "overfitting" in prompt
    told = {r["name"]: r for r in pipeline.recent_rejections(paths)}
    assert "no_edge" not in json.dumps(told["too_weak"])


@pytest.mark.parametrize("desk", BRIEFS)
def test_scores_saved_by_earlier_runs_stay_hidden(desk):
    """The same check on the real logs: each idea comes with its own training results only."""
    paths = Paths(ROOT, desk=desk)
    rejected = [json.loads(x) for x in paths.rejections.read_text("utf-8").splitlines()]
    results = (
        json.loads(paths.retest.read_text("utf-8"))["results"] if paths.retest.exists() else []
    )
    rescored = {r["name"]: r["train"] for r in results if r.get("train")}
    assert all(r["train"] != r["after"] for r in results if r.get("train"))
    told = pipeline.recent_rejections(paths)
    assert len(told) == len(rejected) > 0
    for record, seen in zip(rejected, told, strict=True):
        if record["stage"] in ("bar", "extra_year", "review"):
            assert set(seen) == {"name", "stage", "reason", "train"}
            train = rescored.get(record["name"], record["train"])
            assert seen["train"] == train != record["holdout"]
            assert not re.search(r"\d", seen["stage"] + seen["reason"])
    passed = {r["name"]: r for r in map(json.loads, paths.rounds.read_text("utf-8").splitlines())}
    for seen in pipeline.leaderboard(paths):
        assert set(seen) == {"name", "thesis", "train"}
        assert seen["train"] == rescored.get(seen["name"], passed[seen["name"]]["train"])
    everything = json.dumps(told) + "\n".join(pipeline.idea_history(paths))
    assert not re.search(r"held.?out|not above|baseline", everything, re.I)


def test_the_strategist_starts_with_no_tools_in_an_empty_folder(monkeypatch):
    """Otherwise it could read the logs itself: every score is in the repo."""
    calls = []

    class Result:
        data = {"name": "x", "thesis": "t", "code": "c", "family": "other"}
        cost_usd = 0.0

    def call_agent(prompt, **options):
        calls.append((options["tools"], list(Path(options["cwd"]).iterdir())))
        return Result

    monkeypatch.setattr(strategist, "call_agent", call_agent)
    strategist.propose(STOCKS, [], [], ["AAA"], cost_log=None)
    strategist.fix(STOCKS, "x", "t", "c", "error", cost_log=None)
    assert calls == [([], []), ([], [])]
