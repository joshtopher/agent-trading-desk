"""Save one Pentagon pizza index snapshot: append a line to the given file.

Run hourly by .github/workflows/pizza.yml, which keeps the file on the `pizza-data` branch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from trading.sources.pizza import fetch_dashboard, snapshot


def main(path: str) -> int:
    snap = snapshot(fetch_dashboard())
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(snap) + "\n")
    print(f"Saved {len(snap['venues'])} places at {snap['saved_at']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
