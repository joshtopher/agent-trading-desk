"""Every collector that exists. Only the ones listed in sources.toml ever run."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from trading.sources import base
from trading.sources.congress import CongressTrades
from trading.sources.polymarket import PolymarketFed
from trading.sources.wikipedia import WikipediaViews

COLLECTORS = {c.name: c for c in (WikipediaViews(), PolymarketFed(), CongressTrades())}


def collect_approved(
    symbols: list[str], root: Path = Path("."), start: date = date(2018, 1, 1)
) -> list[str]:
    """Refresh every approved source's file. Returns a line per source on what happened."""
    lines = []
    for name in base.approved(root):
        collector = COLLECTORS.get(name)
        if collector is None:
            lines.append(f"{name}: no such collector, skipped")
            continue
        try:
            rows = collector.fetch(start, date.today(), symbols)
        except Exception as exc:  # keep yesterday's file if a source is down
            lines.append(f"{name}: download failed, kept the saved data ({str(exc)[:120]})")
            continue
        rows = base.merge(base.load_raw(name, root), rows)
        base.save(name, rows, root)
        lines.append(f"{name}: {len(rows)} rows saved")
        lines += [f"{name}: note: {err}" for err in getattr(collector, "errors", [])]
    return lines


def describe_approved(root: Path = Path(".")) -> list[str]:
    """One line per column a strategy can use, for the strategist's prompt."""
    lines = []
    for name in base.approved(root):
        collector = COLLECTORS.get(name)
        if collector is None:
            continue
        for field, meaning in collector.fields.items():
            lines.append(f"sig_{name}_{field}: {meaning} ({collector.description})")
    return lines
