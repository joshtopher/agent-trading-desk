import json

from run_round import dry_run_agents
from trading import pipeline
from trading.engine.data import synthetic_universe


def test_dry_run_rounds_file_everything(tmp_path):
    paths = pipeline.Paths(tmp_path)
    propose, review = dry_run_agents()
    bars = synthetic_universe(("AAA", "BBB", "SPY"), n=500)
    records = [
        pipeline.run_round(bars, propose=propose, review=review, paths=paths) for _ in range(3)
    ]
    stages = [r.stage for r in records]
    assert stages[1] == "lookahead" and stages[2] == "static"
    rounds = [json.loads(x) for x in paths.rounds.read_text().splitlines()]
    assert len(rounds) == 3
    assert len(paths.rejections.read_text().splitlines()) >= 2
    assert "ideas tried" in pipeline.results_markdown(paths)


def test_strategist_only_sees_training_numbers(tmp_path):
    paths = pipeline.Paths(tmp_path)
    paths.rounds.parent.mkdir(parents=True)
    paths.rounds.write_text(
        json.dumps(
            {
                "name": "a",
                "thesis": "t",
                "approved": True,
                "train": {"sharpe": 1},
                "holdout": {"sharpe": 9},
            }
        )
        + "\n"
    )
    paths.approved.mkdir(parents=True)
    (paths.approved / "a.py").write_text("")
    board = pipeline.leaderboard(paths)
    assert board and "holdout" not in json.dumps(board)


def test_rounds_stop_once_the_roster_is_full(tmp_path):
    from run_round import run_rounds

    paths = pipeline.Paths(tmp_path)
    paths.approved.mkdir(parents=True)
    for name in ("a", "b"):
        (paths.approved / f"{name}.py").write_text("")
    propose, review = dry_run_agents()
    bars = synthetic_universe(("AAA", "SPY"), n=400)
    records = run_rounds(bars, 5, propose=propose, review=review, paths=paths, stop_at_live=2)
    assert records == []
