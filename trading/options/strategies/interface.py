"""The contract every options strategy fills.

A strategy is one Python file that defines three things:

    STRUCTURE = "long_call"
    DAYS_TO_EXPIRY = 14
    def generate_signals(bars: pandas.DataFrame) -> pandas.Series

STRUCTURE is the kind of position it holds, always the same one:
- long_call: buy a call at today's price. Bets the stock rises soon.
- long_put: buy a put at today's price. Bets the stock falls soon.
- bull_call_spread / bear_put_spread: the same bets, cheaper, with the gain capped one
  expected move away.
- bull_put_spread / bear_call_spread: sell an option half an expected move away and buy one
  further out. Paid up front; keeps it if the stock doesn't fall (or rise) much.
- straddle: buy a call and a put at today's price. Bets on a big move either way.
- iron_condor: sell a put and a call one expected move out, buy both further out. Paid up
  front; bets the stock stays in a range.
- covered_call: own 100 shares and sell a call above. cash_secured_put: sell a put below with
  the cash set aside. Both only fit stocks under about $60.
DAYS_TO_EXPIRY is a whole number from 2 to 45. The desk uses the first expiry at least that far
away, and picks real listed contracts itself.

generate_signals runs on each stock separately. `bars` holds one row per minute of regular
trading (9:30 to 16:00), indexed by New York time (oldest first): open, high, low, close,
volume, plus
- day_open and prev_close: today's first price and yesterday's last price
- minutes_left: minutes until today's close
- mkt_close: SPY's price (the market) at the same minute
- iv: yesterday's implied volatility, how much the options market expected the stock to move
  over a year (0.30 = 30%). High iv means options are expensive.
- iv_rank: where that iv sits among the past year's values, 0 = lowest, 1 = highest
iv and iv_rank are NaN on the earliest days. Return a Series on the same index: 1.0 while the
strategy wants to hold the position, 0.0 while it doesn't. The row for minute t may use rows up
to and including t. Orders fill in the next minute, buying above and selling below the last
trade, which costs roughly 2 to 3% of the option's price per round trip. So trade rarely: a
strategy that opens more than 2 positions per stock per week is rejected.

A position closes when the signal goes to 0, or at 3 PM on expiry day. After an expiry it opens
again only once the signal has gone to 0 and back to 1. After a position loses money, that stock
is skipped for 30 days (the US wash sale rule).

Signals may look back at most 20 trading days (7,800 rows), because the live program only loads
that much. Use fast vectorized pandas or numpy: there are about 280,000 rows per stock.

Allowed imports: numpy, pandas, math. No file, network or process access.
"""

from __future__ import annotations

import ast

import pandas as pd

ALLOWED_IMPORTS = frozenset({"numpy", "pandas", "math"})
BAR_COLUMNS = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "day_open",
    "prev_close",
    "minutes_left",
    "mkt_close",
    "iv",
    "iv_rank",
)
STRUCTURE_NAMES = (
    "long_call",
    "long_put",
    "bull_call_spread",
    "bear_put_spread",
    "bull_put_spread",
    "bear_call_spread",
    "straddle",
    "iron_condor",
    "covered_call",
    "cash_secured_put",
)
MIN_DAYS, MAX_DAYS = 2, 45
LOOKBACK_DAYS = 20


class ContractError(ValueError):
    pass


class Signals(dict):
    """{stock: signal per minute}, plus what to hold while the signal is on."""

    def __init__(self, signals: dict[str, pd.Series], structure: str, days_to_expiry: int):
        super().__init__(signals)
        self.structure = structure
        self.days_to_expiry = days_to_expiry


def read_settings(source: str) -> tuple[str, int]:
    """STRUCTURE and DAYS_TO_EXPIRY, read from the code without running it."""
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ("STRUCTURE", "DAYS_TO_EXPIRY"):
                if not isinstance(node.value, ast.Constant):
                    raise ContractError(f"{target.id} must be a plain value")
                found[target.id] = node.value.value
    structure, days = found.get("STRUCTURE"), found.get("DAYS_TO_EXPIRY")
    if structure not in STRUCTURE_NAMES:
        raise ContractError(f"STRUCTURE must be one of {', '.join(STRUCTURE_NAMES)}")
    if type(days) is not int or not MIN_DAYS <= days <= MAX_DAYS:
        raise ContractError(f"DAYS_TO_EXPIRY must be a whole number, {MIN_DAYS} to {MAX_DAYS}")
    return structure, days


def validate_signal(signal: pd.Series, bars: pd.DataFrame) -> pd.Series:
    """Check a strategy's output and return it as clean floats."""
    if not isinstance(signal, pd.Series) or not signal.index.equals(bars.index):
        raise ContractError("the signal must be a Series with the same index as bars")
    values = pd.to_numeric(signal, errors="coerce").astype(float)
    if values.isna().any():
        raise ContractError("the signal contains NaN or non-numbers")
    if not values.isin((0.0, 1.0)).all():
        raise ContractError("the signal must be 0.0 or 1.0")
    return values
