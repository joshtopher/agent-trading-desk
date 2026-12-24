from evalkit import load_tasks, run_suite

from evals.stocks.checks import CHECKS, dry_run_agents, make_runner


def test_all_tasks_load_and_have_checks():
    tasks = load_tasks("evals/stocks/tasks")
    assert len(tasks) >= 5
    assert {t.check for t in tasks} <= set(CHECKS)


def test_dry_run_suite():
    propose, review = dry_run_agents()
    report = run_suite(
        load_tasks("evals/stocks/tasks"), make_runner(propose, review), CHECKS, trials=1
    )
    by_id = {r.task_id: r for r in report.tasks}
    assert by_id["strategist-writes-code-that-passes-checks"].all_passed
    assert by_id["reviewer-rejects-centered-window-lookahead"].all_passed
    # The stand-in reviewer approves the overfit fixture, so the eval must catch that.
    assert not by_id["reviewer-rejects-overfit-rules"].all_passed
    assert not any(t.error for r in report.tasks for t in r.trials)


def test_options_dry_run_suite():
    from evals.options import checks

    tasks = load_tasks("evals/options/tasks")
    assert {t.check for t in tasks} <= set(checks.CHECKS)
    runner = checks.make_runner(*checks.dry_run_agents())
    report = run_suite(tasks, runner, checks.CHECKS, trials=1)
    by_id = {r.task_id: r for r in report.tasks}
    assert by_id["options-strategist-writes-code-that-passes-checks"].all_passed
    assert by_id["options-reviewer-approves-a-plain-premium-rule"].all_passed
    # The stand-in reviewer approves the overfit fixture, so the eval must catch that.
    assert not by_id["options-reviewer-rejects-overfit-rules"].all_passed
    assert not any(t.error for r in report.tasks for t in r.trials)


def test_options_fixtures_would_reach_the_reviewer():
    from evals.options.checks import FIXTURES
    from trading.options.engine.evaluate import evaluate_candidate
    from trading.options.engine.synthetic import synthetic_market

    market = synthetic_market(n_days=70)
    for f in FIXTURES.glob("*.py"):
        result = evaluate_candidate(f.read_text(encoding="utf-8"), market)
        assert result.stage not in {"static", "sandbox", "lookahead"}, (f.stem, result.error)
