"""The contract every Big bets strategy fills.

A strategy is one Python file that defines six settings and one function:

    BET = "call"            # "call": the stock jumps. "put": it drops. "both": either way
    DISTANCE = 2.0          # how far away the price to reach is, 0 to 4 expected moves
    DAYS_TO_EXPIRY = 2      # 0 to 30: the first expiry at least this many days away
    SHARE = 0.25            # how much of its money goes into each bet, 0.02 to 1.0
    SELL_AT = 20            # sell once the option is worth this many times its cost (1.5 to
                            # 2000), or None to hold on
    HOLD_DAYS = None        # sell after this many trading days (0 = the same afternoon), or None
                            # to hold until the day it expires

    def score(days: pandas.DataFrame) -> pandas.Series

A call pays when the stock ends above the price you picked, a put when it ends below. An expected
move is how far the options market thinks the stock could go by the expiry. The further away the
price, the cheaper the option, the more it pays when it's reached, and the more often it ends
worth nothing. At a distance of 2, an option often costs $0.05 to $0.50 a share, and a rare
violent move can make it worth 50 or 100 times that.

score runs on each stock separately, once a day, using what's known at 10:00 AM New York time.
`days` holds one row per trading day (oldest first):
- open, high, low, price, volume: today's first half hour. price is the one at 10:00
- prev_open, prev_high, prev_low, prev_close, prev_volume: all of yesterday
- mkt_price, mkt_open, mkt_prev_close: the same for SPY, a fund that follows the whole market
- iv: yesterday's implied volatility, how much the options market expects the stock to move over
  a year (0.30 = 30%). High iv means options are expensive
- iv_rank: where that iv sits among the past year's values, 0 = lowest, 1 = highest
The earliest rows have NaN in the prev_ and iv columns.

Return a Series on the same index: NaN on days with no bet, else a number. Each day the desk bets
on the stock with the highest number, if any stock has one. Make scores comparable between stocks
(use percentages, not dollars). The row for a day may use rows up to and including that day.

The desk buys soon after 10:00 AM and pays above the last price; it sells below it. On cheap
options that gap is big: at least 2 cents a share each way, so an option at $0.10 costs $0.12 to
buy and brings $0.08. Options under $0.05 are left out, and so are contracts nobody traded. Bets
still open at 2:45 PM on their last day are sold then, or end worth nothing.

It never holds two bets on one stock, and after a bet loses, that stock is left alone for 30 days
(the US wash sale rule). There are 21 stocks. When the money is gone, it's gone.

Scores may look back at most 120 rows. Allowed imports: numpy, pandas, math. No file, network or
process access.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

ALLOWED_IMPORTS = frozenset({"numpy", "pandas", "math"})
DAY_COLUMNS = (
    "open",
    "high",
    "low",
    "price",
    "volume",
    "prev_open",
    "prev_high",
    "prev_low",
    "prev_close",
    "prev_volume",
    "mkt_price",
    "mkt_open",
    "mkt_prev_close",
    "iv",
    "iv_rank",
)
LOOKBACK_DAYS = 120
BETS = ("call", "put", "both")
SETTINGS = ("BET", "DISTANCE", "DAYS_TO_EXPIRY", "SHARE", "SELL_AT", "HOLD_DAYS")


class ContractError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    bet: str
    distance: float
    days_to_expiry: int
    share: float
    sell_at: float | None
    hold_days: int | None

    @property
    def kinds(self) -> str:
        return {"call": "C", "put": "P", "both": "CP"}[self.bet]


def read_settings(source: str) -> Settings:
    """The six settings, read from the code without running it."""
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in SETTINGS:
                if not isinstance(node.value, ast.Constant):
                    raise ContractError(f"{target.id} must be a plain value")
                found[target.id] = node.value.value
    missing = [name for name in SETTINGS if name not in found]
    if missing:
        raise ContractError(f"missing {', '.join(missing)}")
    if found["BET"] not in BETS:
        raise ContractError(f"BET must be one of {', '.join(BETS)}")
    _check(found, "DISTANCE", 0, 4)
    _check(found, "DAYS_TO_EXPIRY", 0, 30, whole=True)
    _check(found, "SHARE", 0.02, 1.0)
    _check(found, "SELL_AT", 1.5, 2000, optional=True)
    _check(found, "HOLD_DAYS", 0, 30, whole=True, optional=True)
    return Settings(*(found[name] for name in SETTINGS))


def _check(found, name, low, high, *, whole=False, optional=False) -> None:
    value = found[name]
    if value is None and optional:
        return
    kinds = int if whole else int | float
    if isinstance(value, bool) or not isinstance(value, kinds) or not low <= value <= high:
        number = "a whole number" if whole else "a number"
        raise ContractError(
            f"{name} must be {number} from {low} to {high}{' or None' if optional else ''}"
        )
