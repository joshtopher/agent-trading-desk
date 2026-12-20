"""The wash sale rule, applied to a strategy's positions in backtests.

The US tax rule: if you sell a stock at a loss and buy the same stock within 30 days before
or after, the loss doesn't count on your taxes yet. A bot that trades the same stocks again
and again can trip it constantly, so every strategy is scored as if it followed two habits:

1. After selling at a loss, it doesn't buy that stock again for 30 days.
2. When it sells at a loss while still holding shares bought in the last 30 days, it sells
   the whole position, so no recently bought shares are left behind.

Positions are fractions of a symbol's share of the money (0 to 1); the rule tracks lots
(when each piece was bought and at what price), first in, first out.
"""

from __future__ import annotations

import pandas as pd

WINDOW_DAYS = 30
EPS = 1e-9


def apply_wash_rule(positions: pd.Series, close: pd.Series) -> pd.Series:
    """Return the positions the strategy would really hold while avoiding wash sales."""
    out = []
    lots: list[list] = []  # [bought_on, size, price]
    blocked_until = None
    for day, target in positions.items():
        price = float(close.loc[day])
        held = sum(lot[1] for lot in lots)
        target = float(target)
        if target > held + EPS:
            if blocked_until is None or day > blocked_until:
                lots.append([day, target - held, price])
                held = target
        elif target < held - EPS:
            to_sell = held - target
            sold_cost, sold, rest = 0.0, 0.0, []
            for lot in lots:
                take = min(lot[1], to_sell - sold)
                if take > EPS:
                    sold_cost += take * lot[2]
                    sold += take
                if lot[1] - take > EPS:
                    rest.append([lot[0], lot[1] - take, lot[2]])
            loss = sold > EPS and price * sold < sold_cost - EPS
            if loss:
                recent = [lot for lot in rest if (day - lot[0]).days <= WINDOW_DAYS]
                if recent:
                    rest = []  # sell everything, so no recently bought shares are kept
                blocked_until = day + pd.Timedelta(days=WINDOW_DAYS)
            lots = rest
            held = sum(lot[1] for lot in lots)
        out.append(held)
    return pd.Series(out, index=positions.index, dtype=float)
