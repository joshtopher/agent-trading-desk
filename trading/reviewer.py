"""The reviewer: the toolkit's reviewbot with trading-specific reasons."""

from __future__ import annotations

from reviewbot import Verdict, review

REASONS = {
    "lookahead_bias": "a signal uses data from after the day it is for",
    "overfitting": "magic numbers, many tuned parameters, or rules that fit noise",
    "unsafe_code": "tries file, network or process access, or anything outside the contract",
    "no_edge": "no plausible reason this should beat buy-and-hold after costs",
    "messy_code": "hard to read, misleading names, or dead code",
}

INSTRUCTIONS = (
    "You review daily-bar trading strategies before they reach a paper account. Automated checks "
    "already ran: a sandbox, a lookahead test and a backtest on held-out data. Look for problems "
    "those checks miss, above all overfitting and subtle lookahead such as centered rolling "
    "windows, shift(-n) or using the whole series to compute a threshold."
)


def review_candidate(
    code: str,
    report: str,
    *,
    cost_log: str | None = "runs/agent_costs.jsonl",
    daily_cap: int | None = 40,
    model: str | None = None,
) -> Verdict:
    return review(
        code,
        report,
        reasons=REASONS,
        instructions=INSTRUCTIONS,
        cost_log=cost_log,
        daily_cap=daily_cap,
        model=model,
    )
