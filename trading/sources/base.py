"""The collector interface, the approval list, and turning saved data into bar columns."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

SIGNALS_DIR = Path("signals")
APPROVALS = Path("sources.toml")
COLUMNS = ["date", "symbol", "field", "value"]


@dataclass
class Collector:
    name: str
    description: str  # what it measures, for the strategist's prompt
    history: str  # how far back free history goes
    fields: dict[str, str]  # field -> what it means
    errors: list[str] = field(default_factory=list)  # parts that failed on the last fetch

    def fetch(self, start: date, end: date, symbols: list[str]) -> pd.DataFrame:
        """Return rows with COLUMNS. `date` is when the value became public."""
        raise NotImplementedError


def approved(root: Path = Path(".")) -> list[str]:
    path = root / APPROVALS
    if not path.exists():
        return []
    return list(tomllib.loads(path.read_text(encoding="utf-8")).get("enabled", []))


def save(name: str, rows: pd.DataFrame, root: Path = Path(".")) -> Path:
    path = root / SIGNALS_DIR / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = rows[COLUMNS].sort_values(["date", "symbol", "field"])
    rows.to_csv(path, index=False)
    return path


def load(names: list[str], root: Path = Path(".")) -> pd.DataFrame:
    """All saved rows for these sources, with the field renamed sig_<source>_<field>."""
    frames = []
    for name in names:
        path = root / SIGNALS_DIR / f"{name}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        df["field"] = f"sig_{name}_" + df["field"].astype(str)
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames, ignore_index=True)


def columns_for(symbol: str, rows: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """sig_* columns for one symbol on these dates. Each day gets the newest value published
    on or before it (rows for "*" apply to every symbol); NaN before the first one."""
    mine = rows[(rows["symbol"] == symbol) | (rows["symbol"] == "*")]
    out = pd.DataFrame(index=index)
    for col, group in mine.groupby("field"):
        series = group.groupby("date")["value"].last().sort_index()
        out[col] = series.reindex(series.index.union(index)).ffill().reindex(index)
    return out
