"""The part of a desk's daily run that both desks share: recheck every strategy, keep the best
ones on the roster, and update each one's money."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from trading.core import sleeves
from trading.core.desk import Desk
from trading.core.paths import Paths, append_jsonl, read_jsonl
from trading.core.recheck import Check, load_state, recheck
from trading.core.roster import Roster, update_roster


def recheck_and_fund(
    desk: Desk, data: Any, paths: Paths, *, equity: float, roster_cap: int, now: datetime
) -> tuple[list[Check], Roster, sleeves.Ledger]:
    """Steps 2 and 3 of the daily loop. `equity` is what the paper account is worth."""
    # 2. Recheck
    print("\n== 2. Recheck ==")
    checks = recheck(desk, data, paths, now=now)
    for c in checks:
        status = "retired" if c.retired else ("passes" if c.passed else f"miss {c.strikes}")
        where = "" if c.retired else f" ({c.status})"
        print(f"{c.name}{where}: {status}{'' if c.passed else ' - ' + '; '.join(c.reasons)}")
    if not checks:
        print("No approved strategies yet.")
    roster = update_roster(checks, paths, cap=roster_cap, now=now)
    for move in roster.moves:
        print(f"Roster: {move}")
    print(f"Live: {len(roster.live)} of at most {roster_cap}; on the bench: {len(roster.bench)}")
    for name, ends in roster.probation.items():
        print(f"{name}: on probation until {ends}")

    # 3. Sleeves
    print("\n== 3. Sleeves ==")
    index = desk.days(data)
    returns = {c.name: desk.daily_returns(c.positions, data) for c in checks if c.positions}
    ledger = sleeves.load(paths.sleeves, equity)
    sleeves.mark_to_market(ledger, returns, index[-1])
    sleeves.rescale(ledger, equity)
    events = sleeves.reconcile(
        ledger,
        roster.live,
        roster.probation,
        cap=roster_cap,
        today=now.date().isoformat(),
        applied_through=index[-2].strftime("%Y-%m-%d"),
    )
    ledger.updated = now.isoformat(timespec="seconds")
    sleeves.save(ledger, paths.sleeves)
    for event in events:
        print(event)
    shares = ledger.shares()
    for name, s in sorted(ledger.sleeves.items(), key=lambda kv: -kv[1]["dollars"]):
        print(f"{name}: ${s['dollars']:,.0f} ({shares[name]:.0%})")
    cash_share = ledger.reserve / ledger.total if ledger.total else 1.0
    print(f"reserve (cash): ${ledger.reserve:,.0f} ({cash_share:.0%})")
    record = {
        "ts": now.isoformat(timespec="seconds"),
        "weights": {k: round(v, 4) for k, v in shares.items()},
        "cash": round(cash_share, 4),
        "events": events,
    }
    append_jsonl(paths.allocation_log, record)
    paths.allocation.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return checks, roster, ledger


def live_markdown(ledger, roster: Roster, checks, paths: Paths, now: datetime) -> str:
    state = load_state(paths)
    lines = [f"Last run: {now:%Y-%m-%d %H:%M} UTC."]
    rows = read_jsonl(paths.equity_log)
    if rows:
        first, last = rows[0]["equity"], rows[-1]["equity"]
        change = last / first - 1 if first else 0.0
        lines.append(f"Paper account: ${last:,.2f} ({change:+.1%} since the first run).")
    lines += [
        "",
        f"{len(roster.live)} strategies trading, {len(roster.bench)} on the bench. "
        "Gain is each sleeve's own return since it opened.",
        "",
        "| Strategy | Status | Sleeve | Share | Gain | Sharpe today |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    shares = ledger.shares()
    by_name = {c.name: c for c in checks}
    for name, s in sorted(ledger.sleeves.items(), key=lambda kv: -kv[1]["dollars"]):
        c = by_name.get(name)
        sharpe = c.holdout.get("sharpe") if c and c.holdout else None
        status = f"probation until {roster.probation[name]}" if name in roster.probation else "live"
        gain = s["dollars"] / s["invested"] - 1 if s["invested"] else 0.0
        lines.append(
            f"| {name} | {status} | ${s['dollars']:,.0f} | {shares[name]:.0%} | {gain:+.1%} | "
            f"{'' if sharpe is None else f'{sharpe:.2f}'} |"
        )
    cash = ledger.reserve / ledger.total if ledger.total else 1.0
    lines.append(f"| Unused cash | | ${ledger.reserve:,.0f} | {cash:.0%} | | |")
    if not ledger.sleeves:
        lines += ["", "No live strategies right now, so the account stays in cash."]
    bench = [c for c in checks if not c.retired and c.status == "bench"]
    if bench:
        info = state.get("bench", {})
        lines += ["", "**On the bench** (rechecked daily, back when a spot opens)", ""]
        for c in sorted(bench, key=lambda c: -(c.holdout.get("sharpe") or -99)):
            since = info.get(c.name, {}).get("date", "")
            lines.append(f"- {c.name}, since {since}: {'passes' if c.passed else 'misses'} today")
    in_play = set(ledger.sleeves) | {c.name for c in bench}
    retired = {k: v for k, v in state.get("retired", {}).items() if k not in in_play}
    if retired:
        lines += ["", "**Retired**", ""]
        for name, info in sorted(retired.items(), key=lambda kv: kv[1]["date"], reverse=True)[:10]:
            lines.append(f"- {name}, {info['date']}: {info['reason'] or info['stage']}")
    return "\n".join(lines)
