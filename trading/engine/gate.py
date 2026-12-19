"""The bar a strategy must clear on held-out data. Starting values; tune them later."""

from __future__ import annotations

from dataclasses import dataclass

from trading.engine.backtest import BacktestResult

MAX_DRAWDOWN = 0.20
MIN_TRADES = 20


@dataclass
class GateResult:
    passed: bool
    reasons: list[str]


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
