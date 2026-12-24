"""Latest signals from every approved strategy, run through the same sandbox and checks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from trading.stocks.engine.data import stopped
from trading.stocks.engine.evaluate import evaluate_candidate


def latest_signals(
    approved_dir: Path, bars: dict[str, pd.DataFrame], tradable: set[str] | None = None
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Return ({strategy: {symbol: latest position}}, notes about what was left out).

    Stocks whose prices have stopped, or that the broker won't trade (when `tradable` is given),
    are left out, so no strategy sets money aside for them.
    """
    gone = {s: f"no prices since {day}" for s, day in stopped(bars).items()}
    if tradable is not None:
        for s in sorted(set(bars) - tradable - set(gone)):
            gone[s] = "the broker won't trade it"
    signals, notes = {}, [f"{s}: left out, {why}" for s, why in gone.items()]
    for path in sorted(approved_dir.glob("*.py")):
        result = evaluate_candidate(path.read_text(encoding="utf-8"), bars)
        if not result.ok:
            notes.append(f"{path.stem}: skipped, failed {result.stage} check now")
            continue
        signals[path.stem] = {
            sym: float(pos.iloc[-1]) for sym, pos in result.positions.items() if sym not in gone
        }
    return signals, notes
