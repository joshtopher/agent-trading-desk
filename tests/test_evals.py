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
