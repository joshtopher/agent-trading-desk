"""Hard limits every order plan must respect. Starting values; tune them later."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RiskLimits:
    max_position_pct: float = 0.10  # at most 10% of the account in any one symbol
    daily_loss_stop_pct: float = 0.03  # down 3% since yesterday's close: no new buys
    min_order_value: float = 50.0  # skip tiny rebalances that only add costs
    kill_switch_file: str = "runs/KILL_SWITCH"


def kill_switch_on(limits: RiskLimits, root: Path = Path(".")) -> bool:
    """Trading stops if the kill switch file exists or TRADING_KILL_SWITCH=1."""
    return (root / limits.kill_switch_file).exists() or os.getenv("TRADING_KILL_SWITCH") == "1"


def daily_loss_hit(equity: float, last_equity: float, limits: RiskLimits) -> bool:
    if last_equity <= 0:
        return False
    return equity / last_equity - 1 <= -limits.daily_loss_stop_pct
