"""The bar a strategy must clear on held-out data. Starting values; tune them later."""

from __future__ import annotations

from dataclasses import dataclass

from trading.core.metrics import BacktestResult

MAX_DRAWDOWN = 0.20
MIN_TRADES = 20


@dataclass
class GateResult:
    passed: bool
    reasons: list[str]


def check_extra_year(candidate: BacktestResult, baseline: BacktestResult) -> GateResult:
    """The second test, on the year before the final one. Beating buy and hold twice, on two
    periods nobody tuned for, is much harder to do by luck than once."""
    if candidate.sharpe > baseline.sharpe:
        return GateResult(True, [])
    return GateResult(
        False,
        [
            f"no_edge_before: Sharpe {candidate.sharpe:.2f} on the year before the final test is "
            f"not above buy-and-hold's {baseline.sharpe:.2f}"
        ],
    )


def check_bar(candidate: BacktestResult, baseline: BacktestResult) -> GateResult:
    reasons = []
    if candidate.sharpe <= baseline.sharpe:
        reasons.append(
            f"no_edge: held-out Sharpe {candidate.sharpe:.2f} is not above "
            f"buy-and-hold's {baseline.sharpe:.2f}"
        )
    if candidate.max_drawdown >= MAX_DRAWDOWN:
        reasons.append(f"too_risky: max drawdown {candidate.max_drawdown:.0%} is over 20%")
    if candidate.trades < MIN_TRADES:
        reasons.append(f"too_few_trades: {candidate.trades} trades, needs {MIN_TRADES}")
    return GateResult(passed=not reasons, reasons=reasons)
