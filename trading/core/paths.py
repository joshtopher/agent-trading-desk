"""Where one desk keeps its strategies, logs and dashboard data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Paths:
    root: Path = Path(".")
    desk: str = "stocks"

    @property
    def strategies(self) -> Path:
        return self.root / "trading" / self.desk / "strategies"

    @property
    def runs(self) -> Path:
        return self.root / "runs" / self.desk

    @property
    def site(self) -> Path:
        return self.root / "site/data" / self.desk

    @property
    def candidates(self) -> Path:
        return self.strategies / "candidates"

    @property
    def approved(self) -> Path:
        return self.strategies / "approved"

    @property
    def retired(self) -> Path:
        return self.strategies / "retired"

    @property
    def benched(self) -> Path:
        return self.strategies / "benched"

    @property
    def roster(self) -> Path:
        return self.runs / "roster.json"

    @property
    def roster_log(self) -> Path:
        return self.runs / "roster.jsonl"

    @property
    def sleeves(self) -> Path:
        return self.runs / "sleeves.json"

    @property
    def allocation(self) -> Path:
        return self.runs / "allocation.json"

    @property
    def allocation_log(self) -> Path:
        return self.runs / "allocations.jsonl"

    @property
    def fingerprints(self) -> Path:
        return self.runs / "fingerprints"

    @property
    def curves(self) -> Path:
        return self.runs / "curves"

    @property
    def rounds(self) -> Path:
        return self.runs / "rounds.jsonl"

    @property
    def rejections(self) -> Path:
        return self.runs / "rejections.jsonl"

    @property
    def retest(self) -> Path:
        return self.runs / "retest.json"

    @property
    def equity_log(self) -> Path:
        return self.runs / "equity.jsonl"

    @property
    def real_log(self) -> Path:
        return self.runs / "real_results.jsonl"

    @property
    def fills(self) -> Path:
        return self.runs / "fills.jsonl"

    @property
    def sent_plans(self) -> Path:
        return self.runs / "sent_plans.jsonl"

    @property
    def plan_targets(self) -> Path:
        return self.runs / "plan_targets.jsonl"

    @property
    def orders(self) -> Path:
        return self.runs / "orders.jsonl"

    @property
    def agent_costs(self) -> Path:
        return self.runs / "agent_costs.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
