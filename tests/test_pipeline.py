import json

from trading.core import pipeline
from trading.core.paths import Paths
from trading.stocks.desk import DESK
from trading.stocks.engine.data import synthetic_universe
from trading.stocks.run_round import dry_run_agents


def test_dry_run_rounds_file_everything(tmp_path):
    paths = Paths(tmp_path)
    propose, review = dry_run_agents()
    bars = synthetic_universe(("AAA", "BBB", "SPY"), n=500)
    records = [
        pipeline.run_round(DESK, bars, propose=propose, review=review, paths=paths)
        for _ in range(3)
    ]
    stages = [r.stage for r in records]
    assert stages[1] == "lookahead" and stages[2] == "static"
    rounds = [json.loads(x) for x in paths.rounds.read_text().splitlines()]
    assert len(rounds) == 3
    assert len(paths.rejections.read_text().splitlines()) >= 2
    assert "ideas tried" in pipeline.results_markdown(paths)


def test_strategist_only_sees_training_numbers(tmp_path):
    paths = Paths(tmp_path)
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
    from trading.core.rounds import run_rounds

    paths = Paths(tmp_path)
    paths.approved.mkdir(parents=True)
    for name in ("a", "b"):
        (paths.approved / f"{name}.py").write_text("")
    propose, review = dry_run_agents()
    bars = synthetic_universe(("AAA", "SPY"), n=400)
    records = run_rounds(DESK, bars, 5, propose=propose, review=review, paths=paths, stop_at_live=2)
    assert records == []


def test_results_use_the_newest_recheck_and_skip_retired(tmp_path):
    paths = Paths(tmp_path)
    paths.rounds.parent.mkdir(parents=True)
    h = {"total_return": 0.01, "sharpe": 1.0, "max_drawdown": 0.01, "trades": 30}
    paths.rounds.write_text(json.dumps({"name": "old", "approved": True, "holdout": h}) + "\n")
    checks = [
        {"name": "live_one", "status": "live", "retired": False, "holdout": h},
        {"name": "bench_one", "status": "bench", "retired": False, "holdout": h},
        {"name": "gone", "status": "live", "retired": True, "holdout": h},
    ]
    paths.roster_log.write_text(json.dumps({"baseline_holdout": h, "checks": checks}) + "\n")
    md = pipeline.results_markdown(paths)
    assert "live_one" in md and "bench_one (benched)" in md
    assert "gone" not in md and "| old |" not in md
