"""Every strategy ever tested, with dates, status and performance, for the dashboard site.

The live loop calls build_history() each run. It writes:
- site/data/<desk>/strategies.json: one row per strategy, plus the paper account's value over time
  and what the market did on the same days (market.py)
- site/data/<desk>/curves/<name>.json: that strategy's performance curves

Performance is the % return of a strategy's own signals (fees and slippage included), so
strategies with different sleeve sizes compare fairly. Each live strategy's sleeve (its
dollars, and what it has made or lost in dollars) is shown next to it.

Two curves per strategy, when they exist:
- "backtest": its held-out period when it was tested (every strategy that ran without errors)
- "live": its own-signal returns since it joined the roster, on real prices
Each row lists the curves it has under "curves", so the site only asks for files that exist.
Roster rows also list "positions": what the strategy wants today with its own money.
The dashboard splits the account's real positions (account.json) between
strategies in proportion to these.

Each row also has the strategy's family (dip buying, trend following, ...) and its status
history: a dated entry each time its status changed (live, probation, bench, retired, rejected).

Rows and curves for strategies that are no longer rechecked (retired, rejected) are kept from
earlier runs, so a retired strategy keeps the live record it had.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from trading.core.desk import Desk
from trading.core.metrics import curve
from trading.core.paths import Paths, read_jsonl
from trading.core.pipeline import family_of
from trading.core.realized import by_strategy
from trading.core.recheck import Check, load_state
from trading.core.roster import FILLING, GRANDFATHERED, Roster


def _iso(ts: str) -> str:
    return ts[:10] if ts else ""


def _round(x, n=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def save_backtest_curve(name: str, curve_data: dict, paths: Paths) -> None:
    paths.curves.mkdir(parents=True, exist_ok=True)
    path = paths.curves / f"{name}.json"
    path.write_text(json.dumps(curve_data), encoding="utf-8")


def _strategy_file(name: str, paths: Paths) -> Path | None:
    for folder in (paths.approved, paths.benched, paths.retired, paths.candidates):
        f = folder / f"{name}.py"
        if f.exists():
            return f
    return None


def ensure_backtest_curves(desk: Desk, names: list[str], data: Any, paths: Paths) -> None:
    """Make the held-out curve once for strategies tested before curves were saved."""
    folder = paths.curves
    _, holdout = desk.split(data)
    for name in names:
        path = folder / f"{name}.json"
        if path.exists():
            continue
        f = _strategy_file(name, paths)
        result = desk.evaluate(f.read_text(encoding="utf-8"), data) if f else None
        if result is not None and result.ok:
            returns = desk.daily_returns(result.positions, data)
            save_backtest_curve(name, curve(returns.loc[holdout]), paths)
        else:
            folder.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")


def _ny_date(ts: str) -> str:
    from zoneinfo import ZoneInfo

    return datetime.fromisoformat(ts).astimezone(ZoneInfo("America/New_York")).date().isoformat()


def real_results(account: dict, owners: dict, wants: dict[str, dict[str, float]]) -> dict:
    """Each strategy's share of the paper account's real positions: {name: {paid, value, profit}}.

    A position belongs to the strategies the last sent plan bought it for (owners, from
    owners.json), split by their slices. A stock not in owners is split between the
    strategies that want it now (wants: {name: {symbol: dollars}}). The site splits the same way.
    """
    out: dict[str, dict] = {}
    for pos in account.get("positions", []):
        sym = pos["symbol"]
        weights = owners.get(sym) or {n: w[sym] for n, w in wants.items() if w.get(sym, 0) > 0}
        weights = {n: w for n, w in weights.items() if n in wants and w > 0}
        total = sum(weights.values())
        for name, w in weights.items():
            f = w / total
            r = out.setdefault(name, {"paid": 0.0, "value": 0.0, "profit": 0.0})
            r["paid"] += (pos.get("cost_basis") or 0) * f
            r["value"] += (pos.get("market_value") or 0) * f
            r["profit"] += (pos.get("unrealized_pl") or 0) * f
    return out


def real_curves(
    log: list[dict],
    budgets: dict[str, float],
    starts: dict[str, str],
    sold: list[dict] = (),
) -> dict:
    """{name: curve} from the real results log: 1 + profit / the money the strategy was given.

    The log has the profit on stocks still owned; `sold` adds what earlier sales made or lost.
    One point per day (the day's last record), starting at 1.0 on the day it joined.
    """
    by_name: dict[str, dict[str, float]] = {}
    for rec in log:
        name, day = rec["strategy"], rec["date"]
        by_name.setdefault(name, {})[day] = rec["profit"] + sold_profit(sold, name, starts, day)
    out = {}
    for name, days in by_name.items():
        budget = budgets.get(name)
        if not budget:
            continue
        dates = sorted(days)
        points = [(d, 1 + days[d] / budget) for d in dates]
        start = starts.get(name)
        if start and start < dates[0]:
            points.insert(0, (start, 1.0))
        out[name] = {
            "dates": [d for d, _ in points],
            "equity": [round(v, 6) for _, v in points],
            "source": "paper account",
        }
    return out


def sold_profit(sold: list[dict], name: str, starts: dict, day: str = "9999") -> float:
    """What a strategy made or lost on stocks it sold, from the day it joined through `day`."""
    since = starts.get(name) or ""
    return sum(
        x["profit"] for x in sold if x["strategy"] == name and since <= _ny_date(x["ts"]) <= day
    )


def record_real_results(out: Path, paths: Paths, rows: list[dict]) -> dict:
    """Log today's real results per roster strategy and return their curves ({} if no account)."""
    account_file, owners_file = out / "account.json", out / "owners.json"
    if not account_file.exists():
        return {}
    account = json.loads(account_file.read_text("utf-8"))
    owners = (
        json.loads(owners_file.read_text("utf-8")).get("owners", {}) if owners_file.exists() else {}
    )
    roster = [r for r in rows if r.get("status") in ("live", "probation")]
    wants = {
        r["name"]: {p["symbol"]: p.get("value_usd") or 0 for p in r.get("positions") or []}
        for r in roster
    }
    results = real_results(account, owners, wants)
    day = _ny_date(account["updated"])
    log_path = paths.real_log
    log = [x for x in read_jsonl(log_path) if x["date"] != day]
    for name in wants:
        r = results.get(name, {"paid": 0.0, "value": 0.0, "profit": 0.0})
        log.append({"date": day, "strategy": name, **{k: round(v, 2) for k, v in r.items()}})
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("".join(json.dumps(x) + "\n" for x in log), encoding="utf-8")
    budgets = {
        r["name"]: (r.get("sleeve_usd") or 0) - (r.get("sleeve_profit_usd") or 0) for r in roster
    }
    starts = {r["name"]: r.get("start") for r in roster}
    sold = by_strategy(sorted(read_jsonl(paths.fills), key=lambda f: f["ts"]), paths)
    for r in roster:
        r["sold_profit_usd"] = round(sold_profit(sold, r["name"], starts), 2)
    return real_curves(log, budgets, starts, sold)


def apply_real_results(out: Path, paths: Paths, rows: list[dict]) -> None:
    """Roster strategies' live results from their real share of the paper account.

    Once the account has positions, each roster row's live curve and gain come from
    record_real_results. Their own-signal curve stays as the fallback (no account yet, tests,
    dry runs).
    """
    curves_dir = out / "curves"
    for name, real in record_real_results(out, paths, rows).items():
        row = next(r for r in rows if r["name"] == name)
        if len(real["dates"]) < 2:
            continue
        (curves_dir / f"{name}.live.json").write_text(json.dumps(real), "utf-8")
        row["gain_pct"] = _round(real["equity"][-1] - 1)
        row["gain_source"] = "live"
        if "live" not in row.get("curves", []):
            row["curves"] = ["live", *row.get("curves", [])]


def _note_status(row: dict, now: datetime) -> None:
    """Add a dated entry to the row's status history when its status changed."""
    history = row.setdefault("status_history", [])
    status = row["status"]
    if history and history[-1]["status"] == status:
        return
    if status in ("retired", "bench") and row.get("end"):
        day = row["end"]
    elif not history:
        day = row.get("start") or row.get("tested")
    else:
        day = None
    history.append({"date": day or now.date().isoformat(), "status": status})


def account_by_day(paths: Paths) -> list[dict]:
    """The account's value at its last check on each New York day."""
    days = {_ny_date(r["ts"]): r["equity"] for r in read_jsonl(paths.equity_log)}
    return [{"date": day, "equity": equity} for day, equity in sorted(days.items())]


def build_history(
    desk: Desk,
    data: Any,
    checks: list[Check],
    roster: Roster,
    ledger,
    paths: Paths | None = None,
    *,
    out_dir: Path | None = None,
    roster_cap: int | None = None,
    now: datetime | None = None,
    market: list[dict] | None = None,
) -> dict:
    paths = paths or Paths(desk=desk.name)
    out = out_dir or paths.site
    now = now or datetime.now(UTC)
    curves_dir = out / "curves"
    curves_dir.mkdir(parents=True, exist_ok=True)

    previous = {}
    old_file = out / "strategies.json"
    if old_file.exists():
        previous = {s["name"]: s for s in json.loads(old_file.read_text("utf-8"))["strategies"]}

    state = load_state(paths)
    rounds = read_jsonl(paths.rounds)
    first_round = {}
    for r in rounds:
        first_round.setdefault(r["name"], r)
    ensure_backtest_curves(desk, list(first_round), data, paths)
    for c in checks:  # strategies added by hand, with no round on record
        first_round.setdefault(c.name, {"name": c.name, "ts": "", "thesis": ""})

    shares = ledger.shares()
    checked = {c.name: c for c in checks if not c.retired}
    retired_now = {c.name for c in checks if c.retired}

    rows = []
    for name, r in first_round.items():
        tested = _iso(r["ts"])
        row = dict(previous.get(name, {}))
        holdout = r.get("holdout") or {}
        row |= {
            "name": name,
            "description": r.get("thesis", ""),
            "family": family_of(r),
            "tested": tested,
            "backtest_gain_pct": _round(holdout.get("total_return", None)),
            "backtest_sharpe": _round(holdout.get("sharpe", None), 2),
            "source": r.get("source") or row.get("source"),
            **r.get("details", {}),
        }
        joined = state.get("joined", {}).get(name)
        if name in checked:
            c = checked[name]
            status = c.status
            if status == "live" and name in roster.probation:
                status = "probation"
            start = tested if joined in (None, GRANDFATHERED, FILLING) else joined
            start = start or _iso(state.get("probation_since", "")) or now.date().isoformat()
            daily = desk.daily_returns(c.positions, data)
            since = daily.loc[daily.index >= pd.Timestamp(start)]
            live_curve = curve(since)
            gain = live_curve["equity"][-1] - 1 if live_curve["equity"] else 0.0
            row |= {
                "status": status,
                "start": start,
                "end": state.get("bench", {}).get(name, {}).get("date")
                if status == "bench"
                else None,
                "gain_pct": _round(gain),
                "gain_source": "live",
                "weight": _round(shares.get(name, 0.0)),
                "sleeve_usd": None,
                "sleeve_profit_usd": None,
                "sharpe_today": _round(c.holdout.get("sharpe"), 2) if c.holdout else None,
                "reason": "; ".join(c.reasons),
            }
            sleeve = ledger.sleeves.get(name)
            if sleeve:
                row["sleeve_usd"] = _round(sleeve["dollars"], 2)
                row["sleeve_profit_usd"] = _round(sleeve["dollars"] - sleeve["invested"], 2)
                row["sleeve_opened"] = sleeve["opened"]
                row["positions"] = desk.holdings(c.positions, data, sleeve["dollars"])
            if status == "probation":
                row["probation_until"] = roster.probation[name]
            (curves_dir / f"{name}.live.json").write_text(json.dumps(live_curve), "utf-8")
        elif name in state.get("retired", {}) or name in retired_now:
            info = state.get("retired", {}).get(name, {})
            row |= {
                "status": "retired",
                "end": info.get("date", row.get("end")),
                "weight": 0.0,
                "sleeve_usd": None,
                "reason": info.get("reason", row.get("reason", "")),
            }
            row.setdefault("start", tested)
        else:
            row |= {
                "status": "rejected",
                "stage": r.get("stage"),
                "reason": r.get("reason") or r.get("stage"),
                "notes": (r.get("notes") or "")[:600],
                "start": tested,
                "end": tested,
                "weight": 0.0,
            }
        if row.get("gain_pct") is None:
            row["gain_pct"] = row["backtest_gain_pct"]
            row["gain_source"] = "backtest" if row["gain_pct"] is not None else None
        _note_status(row, now)
        bt = paths.curves / f"{name}.json"
        if bt.exists() and bt.read_text("utf-8") not in ("", "{}"):
            (curves_dir / f"{name}.backtest.json").write_text(bt.read_text("utf-8"), "utf-8")
        row["curves"] = [
            kind for kind in ("live", "backtest") if (curves_dir / f"{name}.{kind}.json").exists()
        ]
        rows.append(row)

    apply_real_results(out, paths, rows)

    history = {
        "updated": now.isoformat(timespec="seconds"),
        "roster_cap": roster_cap,
        "reserve_usd": _round(ledger.reserve, 2),
        "account": account_by_day(paths),
        "market": market or [],
        "strategies": rows,
    }
    old_file.write_text(json.dumps(history, indent=1) + "\n", encoding="utf-8")
    return history
