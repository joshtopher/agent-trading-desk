"""Run rounds of the agent team for a desk, and write result tables into the README."""

from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path

from agentcall import AgentCallError, DailyCapExceeded
from reviewbot import review as reviewbot_review

from trading.core import pipeline, strategist
from trading.core.desk import Desk
from trading.core.paths import Paths

README = Path("README.md")
IN_ACTIONS = os.getenv("GITHUB_ACTIONS") == "true"


def warn(message: str) -> None:
    """Print a message, and show it as a warning on the GitHub Actions run page."""
    print(f"::warning::{message}" if IN_ACTIONS else f"Note: {message}")


def claude_ready() -> tuple[bool, str]:
    """AI rounds need the claude CLI, and in GitHub Actions the sign-in token secret."""
    if IN_ACTIONS and not os.getenv("CLAUDE_CODE_OAUTH_TOKEN"):
        return False, "add the CLAUDE_CODE_OAUTH_TOKEN secret (from `claude setup-token`)"
    if not shutil.which("claude"):
        return False, "the claude CLI isn't installed"
    return True, ""


def make_agents(
    brief: strategist.Brief,
    reasons: dict[str, str],
    instructions: str,
    *,
    cost_log: Path,
    daily_cap: int,
    model: str | None = None,
):
    """(propose, review, fix): the real agents for one desk, each logging what it costs."""
    calls = {"cost_log": str(cost_log), "daily_cap": daily_cap, "model": model}

    def propose(leaderboard, rejections, symbols, **context):
        return strategist.propose(brief, leaderboard, rejections, symbols, **context, **calls)

    def review(code, report):
        return reviewbot_review(code, report, reasons=reasons, instructions=instructions, **calls)

    def fix(name, thesis, code, error):
        return strategist.fix(brief, name, thesis, code, error, **calls)

    return propose, review, fix


def make_improver(brief: strategist.Brief, *, cost_log: Path, daily_cap: int, model=None):
    """The strategist, asked to rework its own idea after seeing its training results."""

    def improve(name, thesis, code, results):
        try:
            return strategist.improve(
                brief,
                name,
                thesis,
                code,
                results,
                cost_log=str(cost_log),
                daily_cap=daily_cap,
                model=model,
            )
        except DailyCapExceeded:
            raise
        except AgentCallError as exc:  # keep the idea as it was rather than lose the round
            print(f"{name}: improving failed, keeping the last version. {exc}")
            return code, 0.0

    return improve


def run_rounds(
    desk: Desk,
    data,
    rounds: int,
    *,
    propose,
    review,
    paths: Paths,
    fix=None,
    stop_at_live=None,
    require_sources: list[str] | None = None,
    improve=None,
    max_minutes: float | None = None,
) -> list:
    """Run up to `rounds` rounds, stopping early if the daily cap is reached, once
    `stop_at_live` strategies are approved and live, or after `max_minutes`."""
    records = []
    began = time.monotonic()
    for i in range(1, rounds + 1):
        if max_minutes and time.monotonic() - began > max_minutes * 60:
            print(f"Stopping: {max_minutes:g} minutes are up after {i - 1} rounds.")
            break
        if stop_at_live and len(list(paths.approved.glob("*.py"))) >= stop_at_live:
            print(f"Stopping: {stop_at_live} strategies are live, the roster is full.")
            break
        try:
            source = require_sources[(i - 1) % len(require_sources)] if require_sources else None
            record = pipeline.run_round(
                desk,
                data,
                propose=propose,
                review=review,
                paths=paths,
                fix=fix,
                required_source=source,
                improve=improve,
            )
        except DailyCapExceeded as exc:
            print(f"Stopping: {exc}")
            break
        except AgentCallError as exc:
            print(f"Round {i}: agent call failed, skipping. {exc}")
            continue
        verdict = "APPROVED" if record.approved else f"rejected at {record.stage}: {record.reason}"
        using = f" [{record.source}]" if record.source else ""
        print(f"Round {i}{using}: {record.name} -> {verdict}")
        records.append(record)
    return records


def update_readme(markdown: str, start: str, end: str) -> None:
    if not README.exists():
        return
    text = README.read_text(encoding="utf-8")
    if start in text and end in text:
        new = re.sub(f"{start}.*?{end}", lambda _: f"{start}\n{markdown}\n{end}", text, flags=re.S)
        README.write_text(new, encoding="utf-8")
