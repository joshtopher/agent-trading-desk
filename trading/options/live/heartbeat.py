"""Fails if the trading program has gone quiet while the market is open, so GitHub emails Josh.
Run every 30 minutes by .github/workflows/options-heartbeat.yml."""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import UTC, datetime, timedelta

from trading.core import alpaca_paper
from trading.options.live.fast_loop import REPO
from trading.options.live.github import STATUS_BRANCH, STATUS_FILE

QUIET = timedelta(minutes=20)  # it saves its status every 5 minutes


def problem(status: dict | None, now: datetime, opened: datetime | None) -> str:
    """What's wrong, or "". `opened` is when the market opened today, None if it's closed."""
    if opened is None or now - opened < QUIET:
        return ""
    if status is None:
        return "The trading program has never saved a status."
    quiet = now - datetime.fromisoformat(status["updated"])
    if quiet > QUIET:
        return f"The trading program has been quiet for {quiet.total_seconds() / 60:.0f} minutes."
    return ""


def main() -> int:
    desk = "options" if alpaca_paper.keys("options") else "stocks"
    client = alpaca_paper.paper_client(desk)
    clock = client.get_clock()
    opened = None
    if clock.is_open:
        ny = clock.timestamp
        opened = ny.replace(hour=9, minute=30, second=0, microsecond=0)
    url = f"https://raw.githubusercontent.com/{REPO}/{STATUS_BRANCH}/{STATUS_FILE}"
    try:
        with urllib.request.urlopen(url, timeout=30) as res:
            status = json.load(res)
    except OSError:
        status = None
    wrong = problem(status, datetime.now(UTC), opened)
    print(wrong or "All good.")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
