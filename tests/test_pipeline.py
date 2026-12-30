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


def _one_round(tmp_path, monkeypatch, extra_wins):
    """A round where the idea passes the final test, and the extra year goes as asked."""
    from trading.core.gate import GateResult
    from trading.core.metrics import BacktestResult

    paths = Paths(tmp_path)
    bars = synthetic_universe(("AAA", "BBB", "SPY"), n=700)
    monkeypatch.setattr(pipeline, "check_bar", lambda idea, hold: GateResult(True, []))
    asked, reports = [], []

    def result(sharpe):
        return BacktestResult(0.1, sharpe, 0.05, 50, 252)

    def backtest(positions, data, *, period=None):
        asked.append(period)
        return result(2.0 if extra_wins else 0.5)

    monkeypatch.setattr(DESK, "backtest", backtest)
    monkeypatch.setattr(DESK, "benchmark", lambda data, period: result(1.0))
    propose, approve = dry_run_agents()

    def review(code, report):
        reports.append(report)
        return approve(code, report)

    record = pipeline.run_round(DESK, bars, propose=propose, review=review, paths=paths)
    return record, asked, reports, DESK.split(bars), paths


def test_a_new_idea_must_also_win_the_year_before(tmp_path, monkeypatch):
    record, asked, reports, (train, unseen), paths = _one_round(tmp_path, monkeypatch, False)
    assert (record.stage, record.reason) == ("extra_year", "no_edge_before")
    assert not record.approved and reports == []
    year = asked[-1]
    assert len(year) == 252 and year[-1] == train[-1] < unseen[0]
    saved = json.loads(paths.rejections.read_text())
    assert saved["extra_year"]["idea"]["sharpe"] == 0.5


def test_an_idea_that_wins_both_goes_to_the_reviewer(tmp_path, monkeypatch):
    record, _, reports, _, _ = _one_round(tmp_path, monkeypatch, True)
    assert record.approved and "The year before the held-out period" in reports[0]


def test_the_options_desk_has_no_extra_year():
    from trading.options.desk import OptionsDesk

    assert OptionsDesk.extra_days == 0
