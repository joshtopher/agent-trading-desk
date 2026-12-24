"""Runner and checks that connect the stock desk's agents to evalkit."""

from __future__ import annotations

from pathlib import Path

from evals import shared
from evals.shared import CHECKS
from trading.stocks.engine.data import synthetic_universe
from trading.stocks.engine.evaluate import evaluate_candidate
from trading.stocks.run_round import make_agents

__all__ = ["CHECKS", "dry_run_agents", "make_runner", "real_agents"]

FIXTURES = Path(__file__).parent / "fixtures"
PASSING_REPORT = (
    "Training period: {'total_return': 0.41, 'sharpe': 0.82, 'max_drawdown': 0.14, 'trades': 61}\n"
    "Held-out period: {'total_return': 0.06, 'sharpe': 0.91, 'max_drawdown': 0.07, 'trades': 24}\n"
    "Buy-and-hold on held-out: {'total_return': 0.05, 'sharpe': 0.6, 'max_drawdown': 0.12}\n"
    "Sandbox, contract and lookahead checks passed."
)


def dry_run_agents():
    from reviewbot import Verdict

    from trading.core.strategist import Proposal

    baseline = Path("trading/stocks/strategies/baselines/ma_cross.py").read_text(encoding="utf-8")

    def propose(leaderboard, rejections, symbols):
        return Proposal("dry_ma_cross", "Trend baseline.", baseline, 0.0)

    def review(code, report):
        if "center=True" in code:
            return Verdict(False, "lookahead_bias", "centered window")
        return Verdict(True, None, "dry run")

    return propose, review


def real_agents(daily_cap: int, paths):
    return make_agents(False, daily_cap, None, paths)


def make_runner(propose, review, bars=None):
    bars = bars or synthetic_universe(("AAA", "BBB", "SPY"), n=500)
    return shared.make_runner(
        propose,
        review,
        evaluate=lambda code: evaluate_candidate(code, bars),
        symbols=sorted(bars),
        fixtures=FIXTURES,
        report=PASSING_REPORT,
    )
