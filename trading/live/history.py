"""Every strategy ever tested, with dates, status and performance, for the dashboard site.

The live loop calls build_history() each run. It writes:
- site/data/strategies.json: one row per strategy, plus the paper account's value over time
- site/data/curves/<name>.json: that strategy's performance curves

Performance is the % return of a strategy's own signals (equal weight across symbols, fees and
slippage included), so strategies with different sleeve sizes compare fairly. Each live
strategy's sleeve (its dollars, and what it has made or lost in dollars) is shown next to it.

Two curves per strategy, when they exist:
- "backtest": its held-out period when it was tested (every strategy that ran without errors)
- "live": its own-signal returns since it joined the roster, on real prices
Each row lists the curves it has under "curves", so the site only asks for files that exist.
Roster rows also list "positions": the stocks the strategy wants today with its own money.
The dashboard splits the account's real positions (site/data/account.json) between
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

import pandas as pd

from trading.engine.backtest import daily_returns, split_index
from trading.engine.evaluate import evaluate_candidate
from trading.live.recheck import Check, load_state
from trading.live.roster import FILLING, GRANDFATHERED, Roster
from trading.pipeline import Paths, _read_jsonl, family_of

SITE_DATA = Path("site/data")


def _iso(ts: str) -> str:
    return ts[:10] if ts else ""


def _round(x, n=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def curve(returns: pd.Series) -> dict:
    equity = (1 + returns.fillna(0.0)).cumprod()
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in equity.index],
        "equity": [round(float(v), 5) for v in equity],
    }


def backtest_curve(positions: dict[str, pd.Series], bars: dict[str, pd.DataFrame]) -> dict:
    daily, _ = daily_returns(positions, bars)
    _, holdout = split_index(daily.index)
    return curve(daily.loc[holdout])


def save_backtest_curve(name: str, curve_data: dict, paths: Paths) -> None:
    path = paths.root / "runs/curves" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(curve_data), encoding="utf-8")


def _strategy_file(name: str, paths: Paths) -> Path | None:
    for folder in (paths.approved, paths.benched, paths.retired, paths.candidates):
        f = folder / f"{name}.py"
        if f.exists():
            return f
    return None


def ensure_backtest_curves(names: list[str], bars, paths: Paths) -> None:
    """Make the held-out curve once for strategies tested before curves were saved."""
    folder = paths.root / "runs/curves"
    for name in names:
        path = folder / f"{name}.json"
        if path.exists():
            continue
        f = _strategy_file(name, paths)
        result = evaluate_candidate(f.read_text(encoding="utf-8"), bars) if f else None
        if result is not None and result.ok:
            save_backtest_curve(name, backtest_curve(result.positions, bars), paths)
        else:
            folder.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")


def holdings(positions: dict[str, pd.Series], bars: dict[str, pd.DataFrame], dollars: float):
    """The stocks a strategy wants today with its own money: each stock its latest signal is in.

    Money splits like the order planner (planner.strategy_targets): an equal slice per stock it
    wants today, times its signal (0 to 1). The dashboard uses these slices to split the paper
    account's real positions between strategies. "since" is the first day of its current run
    in the stock, and "entry_price" that day's close.
    """
    symbols = sorted(positions)
    latest = {
        s: float(positions[s].reindex(bars[s]["close"].index).fillna(0.0).iloc[-1]) for s in symbols
    }
    wanted = [s for s in symbols if latest[s] > 0]
    out = []
    for sym in symbols:
        closes = bars[sym]["close"]
        pos = positions[sym].reindex(closes.index).fillna(0.0)
        size = float(min(1.0, pos.iloc[-1]))
        if size <= 0:
            continue
        held = (pos > 0).to_numpy()[::-1]
        run = len(held) if held.all() else int(held.argmin())
        since = pos.index[-run]
        entry, price = float(closes.loc[since]), float(closes.iloc[-1])
        value = dollars * size / len(wanted)
        out.append(
            {
                "symbol": sym,
                "size": _round(size, 3),
                "value_usd": _round(value, 2),
                "shares": _round(value / price, 2) if price else None,
                "price": _round(price, 2),
                "since": since.strftime("%Y-%m-%d"),
                "entry_price": _round(entry, 2),
                "gain_pct": _round(price / entry - 1) if entry else None,
            }
        )
    return out


REAL_LOG = "runs/real_results.jsonl"


def _ny_date(ts: str) -> str:
    from zoneinfo import ZoneInfo

    return datetime.fromisoformat(ts).astimezone(ZoneInfo("America/New_York")).date().isoformat()


def real_results(account: dict, owners: dict, wants: dict[str, dict[str, float]]) -> dict:
    """Each strategy's share of the paper account's real positions: {name: {paid, value, profit}}.

    A position belongs to the strategies the last sent plan bought it for (owners, from
    site/data/owners.json), split by their slices. A stock not in owners is split between the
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


def real_curves(log: list[dict], budgets: dict[str, float], starts: dict[str, str]) -> dict:
    """{name: curve} from the real results log: 1 + profit / the money the strategy was given.

    One point per day (the day's last record), starting at 1.0 on the day it joined.
    """
    by_name: dict[str, dict[str, float]] = {}
    for rec in log:
        by_name.setdefault(rec["strategy"], {})[rec["date"]] = rec["profit"]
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
    log_path = paths.root / REAL_LOG
    log = [x for x in _read_jsonl(log_path) if x["date"] != day]
    for name in wants:
        r = results.get(name, {"paid": 0.0, "value": 0.0, "profit": 0.0})
        log.append({"date": day, "strategy": name, **{k: round(v, 2) for k, v in r.items()}})
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("".join(json.dumps(x) + "\n" for x in log), encoding="utf-8")
    budgets = {
        r["name"]: (r.get("sleeve_usd") or 0) - (r.get("sleeve_profit_usd") or 0) for r in roster
    }
    starts = {r["name"]: r.get("start") for r in roster}
    return real_curves(log, budgets, starts)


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


def _latest_by_date(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for r in rows:
        out[_iso(r["ts"])] = r
    return out


def build_history(
    bars: dict[str, pd.DataFrame],
    checks: list[Check],
    roster: Roster,
    ledger,
    paths: Paths | None = None,
    *,
    out_dir: Path | None = None,
    roster_cap: int | None = None,
    now: datetime | None = None,
) -> dict:
    paths = paths or Paths()
    out = out_dir or (paths.root / SITE_DATA)
    now = now or datetime.now(UTC)
    curves_dir = out / "curves"
    curves_dir.mkdir(parents=True, exist_ok=True)

    previous = {}
    old_file = out / "strategies.json"
    if old_file.exists():
        previous = {s["name"]: s for s in json.loads(old_file.read_text("utf-8"))["strategies"]}

    state = load_state(paths)
    rounds = _read_jsonl(paths.rounds)
    first_round = {}
    for r in rounds:
        first_round.setdefault(r["name"], r)
    ensure_backtest_curves(list(first_round), bars, paths)
    for c in checks:  # strategies added by hand, with no round on record
        first_round.setdefault(c.name, {"name": c.name, "ts": "", "thesis": ""})

    shares = ledger.shares()
    equity_rows = _read_jsonl(paths.root / "runs/equity.jsonl")
    equity_by_day = _latest_by_date(equity_rows)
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
        }
        joined = state.get("joined", {}).get(name)
        if name in checked:
            c = checked[name]
            status = c.status
            if status == "live" and name in roster.probation:
                status = "probation"
            start = tested if joined in (None, GRANDFATHERED, FILLING) else joined
            start = start or _iso(state.get("probation_since", "")) or now.date().isoformat()
            daily, _ = daily_returns(c.positions, bars)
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
                row["positions"] = holdings(c.positions, bars, sleeve["dollars"])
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
        bt = paths.root / "runs/curves" / f"{name}.json"
        if bt.exists() and bt.read_text("utf-8") not in ("", "{}"):
            (curves_dir / f"{name}.backtest.json").write_text(bt.read_text("utf-8"), "utf-8")
        row["curves"] = [
            kind for kind in ("live", "backtest") if (curves_dir / f"{name}.{kind}.json").exists()
        ]
        rows.append(row)

    apply_real_results(out, paths, rows)

    account = [{"date": day, "equity": rec["equity"]} for day, rec in sorted(equity_by_day.items())]
    data = {
        "updated": now.isoformat(timespec="seconds"),
        "roster_cap": roster_cap,
        "reserve_usd": _round(ledger.reserve, 2),
        "account": account,
        "strategies": rows,
    }
    old_file.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return data
