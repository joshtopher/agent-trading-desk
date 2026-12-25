"""Hard limits every order plan must respect. Starting values; tune them later."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RiskLimits:
    max_position_pct: float = 0.10  # at most 10% of the account in any one symbol
    daily_loss_stop_pct: float = 0.03  # down 3% since yesterday's close: no new buys
    min_order_value: float = 50.0  # skip tiny top-ups and trims that only add costs
    min_open_close_value: float = 1.0  # first buys and full exits: the broker's smallest order


def daily_loss_hit(equity: float, last_equity: float, limits: RiskLimits) -> bool:
    if last_equity <= 0:
        return False
    return equity / last_equity - 1 <= -limits.daily_loss_stop_pct
