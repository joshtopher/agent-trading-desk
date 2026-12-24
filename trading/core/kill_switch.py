"""One switch that stops every desk from trading."""

from __future__ import annotations

import os
from pathlib import Path

KILL_SWITCH_FILE = "runs/KILL_SWITCH"


def kill_switch_on(root: Path = Path(".")) -> bool:
    """Trading stops if the kill switch file exists or TRADING_KILL_SWITCH=1."""
    return (root / KILL_SWITCH_FILE).exists() or os.getenv("TRADING_KILL_SWITCH") == "1"
