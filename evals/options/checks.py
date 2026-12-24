"""Runner and checks that connect the options desk's agents to evalkit."""

from __future__ import annotations

from pathlib import Path

from evals import shared
from evals.shared import CHECKS
from trading.options import daily_loop
from trading.options.engine.evaluate import evaluate_candidate
from trading.options.engine.synthetic import synthetic_market

__all__ = ["CHECKS", "dry_run_agents", "make_runner", "real_agents"]

FIXTURES = Path(__file__).parent / "fixtures"
PASSING_REPORT = (
    "Training period: {'total_return': 0.38, 'sharpe': 1.02, 'max_drawdown': 0.13, 'trades': 188}\n"
    "Held-out period: {'total_return': 0.08, 'sharpe': 1.21, 'max_drawdown': 0.06, 'trades': 47}\n"
    "Buying and keeping the 21 stocks on held-out: {'total_return': 0.05, 'sharpe': 0.8, "
    "'max_drawdown': 0.12}\n"
    "Sandbox, contract and lookahead checks passed."
)


def dry_run_agents():
    from reviewbot import Verdict

    propose, _, _ = daily_loop.dry_run_agents()

    def review(code, report):
        if "iron_condor" in code:
            return Verdict(False, "wrong_structure", "dry run")
        return Verdict(True, None, "dry run")

    return propose, review


def real_agents(daily_cap: int, paths):
    return daily_loop.make_agents(False, daily_cap, None, paths)


def make_runner(propose, review, market=None):
    market = market or synthetic_market(n_days=70)
    return shared.make_runner(
        propose,
        review,
        evaluate=lambda code: evaluate_candidate(code, market),
        symbols=sorted(market.minutes),
        fixtures=FIXTURES,
        report=PASSING_REPORT,
    )
