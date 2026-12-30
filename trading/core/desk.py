"""What a desk has to provide so the shared code can run it: rounds, recheck, roster, sleeves
and the dashboard's history all work through this class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from trading.core.checks import EvalResult
from trading.core.metrics import HOLDOUT_DAYS, BacktestResult, split_index


class Desk(ABC):
    """One desk. `data` is whatever prices it tests on; only the desk looks inside it."""

    name: str
    # What to call the benchmark in the reviewer's report.
    benchmark_name: str = "Buy-and-hold"

    @abstractmethod
    def symbols(self, data: Any) -> list[str]:
        """What strategies can trade."""

    @abstractmethod
    def days(self, data: Any) -> pd.DatetimeIndex:
        """Every trading day in the data."""

    @abstractmethod
    def evaluate(self, source: str, data: Any) -> EvalResult:
        """Run a strategy in the sandbox and check it obeys the contract and can't peek."""

    @abstractmethod
    def daily_returns(self, positions: dict[str, pd.Series], data: Any) -> pd.Series:
        """The strategy's return each day, with costs."""

    @abstractmethod
    def backtest(
        self, positions: dict[str, pd.Series], data: Any, *, period: pd.DatetimeIndex | None = None
    ) -> BacktestResult:
        """Score a strategy, optionally over one period only."""

    @abstractmethod
    def benchmark(self, data: Any, period: pd.DatetimeIndex) -> BacktestResult:
        """What a strategy has to beat."""

    @abstractmethod
    def daily_positions(self, positions: dict[str, pd.Series], data: Any) -> dict[str, pd.Series]:
        """Positions with one value per day, to compare strategies with each other."""

    @abstractmethod
    def holdings(self, positions: dict[str, pd.Series], data: Any, dollars: float) -> list[dict]:
        """What the strategy wants to own now with this much money, for the dashboard."""

    # How many times the strategist may improve a new idea on the training period before its one
    # final test. 0: it's tested as first written.
    revisions: int = 0
    # The kinds of strategy to rotate through, so ideas don't all look alike. Empty: any.
    kinds: tuple[str, ...] = ()

    # Days before the final test that a new idea must also beat the benchmark on. 0: no such test.
    extra_days: int = 0

    def extra_year(self, data: Any) -> pd.DatetimeIndex:
        """Those days. The strategist is never told how an idea did on them."""
        train, _ = self.split(data)
        return train[-self.extra_days :] if self.extra_days else train[:0]

    def kind_of(self, source: str) -> str | None:
        """Which of `kinds` a strategy file is."""
        return None

    def training_report(
        self, positions: dict[str, pd.Series], data: Any
    ) -> tuple[BacktestResult, str]:
        """(score, notes) for the training period alone. The notes go to the strategist, so
        nothing in them may depend on the unseen days."""
        train, _ = self.split(data)
        return self.backtest(positions, data, period=train), ""

    def signal_columns(self, root) -> list[str]:
        """Extra data columns to tell the strategist about."""
        return []

    def details(self, positions: dict[str, pd.Series]) -> dict:
        """Facts about the strategy itself to show on the dashboard, by field name."""
        return {}

    def extra_scores(self, positions: dict[str, pd.Series], data: Any, period) -> dict:
        """More numbers to save with each recheck, by field name."""
        return {}

    def split(self, data: Any) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
        """(training days, unseen days)."""
        return split_index(self.days(data), HOLDOUT_DAYS)
