"""Score an idea on the practice years, and say what's wrong with it.

Three sets of dates, oldest first. Ideas are written and improved on the practice years alone:

- Practice: every try. Claude is told the results of each year.
- Check year: only finished ideas, to see whether they also work on a year they weren't built on.
- Exam: the newest 6 months, the final test. Nothing here touches it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from trading.core import metrics
from trading.core.evolve import luckiest

PRACTICE_END = "2025-06-30"
CHECK_END = "2026-06-24"  # the exam months start after this
YEAR = pd.offsets.DateOffset(years=1)

MAX_DRAWDOWN = 0.20
MIN_TRADES_A_YEAR = 40
MIN_GAIN_A_YEAR = 0.02
IN_STEP = 0.8  # how closely two ideas' daily gains may move together, where 1 is identical


@dataclass
class Practice:
    score: float
    broken: list[str]  # rules it breaks, in words
    years: list[dict]
    gain_a_year: float
    sharpe: float
    max_drawdown: float
    trades_a_year: float
    edge: float  # its lead over buy and hold, in standard deviations (see beats_luck)
    returns: pd.Series = field(repr=False, default=None)

    @property
    def ok(self) -> bool:
        return not self.broken

    def as_dict(self) -> dict:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "returns"}
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def practice_years(index: pd.DatetimeIndex) -> list[pd.DatetimeIndex]:
    """Full years counted back from the end. What's left at the start only warms up averages."""
    out, end = [], index[-1]
    while end - YEAR >= index[0]:
        out.append(index[(index > end - YEAR) & (index <= end)])
        end = end - YEAR
    return out[::-1]


def judge(
    returns: pd.Series, doubled: pd.Series, positions: pd.DataFrame, hold: pd.Series
) -> Practice:
    """`returns` are the idea's daily gains after costs, `doubled` the same with costs twice as
    high, `hold` buy and hold's. The score is its Sharpe minus buy and hold's, averaged over the
    years, minus half the spread between years, so one great year can't carry an idea."""
    blocks = practice_years(returns.index)
    years = [
        {
            "year": f"{y[0]:%b %Y} to {y[-1]:%b %Y}",
            "gain": round(float((1 + returns[y]).prod() - 1), 4),
            "sharpe": round(metrics.sharpe(returns[y]), 2),
            "hold_sharpe": round(metrics.sharpe(hold[y]), 2),
            "trades": metrics.count_trades(positions.loc[y]),
        }
        for y in blocks
    ]
    leads = np.array([metrics.sharpe(returns[y]) - metrics.sharpe(hold[y]) for y in blocks])
    scored = blocks[0].append(blocks[1:])
    r, twice, held = returns[scored], doubled[scored], hold[scored]
    equity = pd.concat([pd.Series([1.0]), (1 + r).cumprod()], ignore_index=True)
    gain = float(equity.iloc[-1] ** (1 / len(blocks)) - 1)
    drop = metrics.max_drawdown(equity)
    trades = sum(y["trades"] for y in years) / len(blocks)

    broken = []
    if drop >= MAX_DRAWDOWN:
        broken.append(f"fell {drop:.0%} from a high (the limit is {MAX_DRAWDOWN:.0%})")
    if trades < MIN_TRADES_A_YEAR:
        broken.append(f"made {trades:.0f} trades a year (at least {MIN_TRADES_A_YEAR})")
    if gain < MIN_GAIN_A_YEAR:
        broken.append(f"gained {gain:.1%} a year (at least {MIN_GAIN_A_YEAR:.0%})")
    if (1 + twice).prod() <= 1:
        broken.append("loses money when trading costs double")
    return Practice(
        score=float(leads.mean() - leads.std(ddof=1) / 2),
        broken=broken,
        years=years,
        gain_a_year=gain,
        sharpe=metrics.sharpe(r),
        max_drawdown=drop,
        trades_a_year=trades,
        edge=edge(r, held),
        returns=returns,
    )


def edge(returns: pd.Series, hold: pd.Series) -> float:
    """The idea's lead over buy and hold in Sharpe, divided by how much that lead moves by luck
    (Jobson and Korkie's test). About 0 for a useless idea, and rarely over 2."""
    if returns.std() == 0:
        return float("-inf")
    together = float(np.corrcoef(returns, hold)[0, 1])
    luck = np.sqrt(max(2 - 2 * together, 1e-9) * metrics.TRADING_DAYS / len(returns))
    return float((metrics.sharpe(returns) - metrics.sharpe(hold)) / luck)


def beats_luck(result: Practice, tries: int) -> bool:
    """Whether its lead is bigger than the luckiest of this many useless ideas would show."""
    return result.edge > luckiest(tries)


def in_step(a: pd.Series, b: pd.Series) -> bool:
    """Whether two ideas' daily gains rise and fall nearly together."""
    if a.std() == 0 or b.std() == 0:
        return a.std() == b.std()
    return float(np.corrcoef(a, b)[0, 1]) >= IN_STEP
