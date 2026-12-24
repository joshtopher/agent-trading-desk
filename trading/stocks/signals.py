"""Latest signals from every approved strategy, run through the same sandbox and checks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from trading.stocks.engine.evaluate import evaluate_candidate


def latest_signals(
    approved_dir: Path, bars: dict[str, pd.DataFrame]
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Return ({strategy: {symbol: latest position}}, notes about strategies skipped)."""
    signals, notes = {}, []
    for path in sorted(approved_dir.glob("*.py")):
        result = evaluate_candidate(path.read_text(encoding="utf-8"), bars)
        if not result.ok:
            notes.append(f"{path.stem}: skipped, failed {result.stage} check now")
            continue
        signals[path.stem] = {sym: float(pos.iloc[-1]) for sym, pos in result.positions.items()}
    return signals, notes
