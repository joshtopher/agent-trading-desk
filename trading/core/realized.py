"""What each strategy made or lost on stocks it has sold.

The broker drops a stock from the account's positions once it's sold, and its profit with it. So
each sale is worked out from the broker's own record of trades: the price it sold for, less the
average price paid. It's credited to the strategies that let go of the stock, which is the
difference between the plan that sold it and the plan before.
"""

from __future__ import annotations

import json
from datetime import datetime

from trading.core.paths import Paths, append_jsonl, read_jsonl

Targets = dict[str, dict[str, float]]  # strategy -> stock -> its slice of the account


def save_targets(plan: dict, paths: Paths) -> None:
    """Keep a sent plan's targets, since the next plan replaces the file."""
    targets = plan.get("strategy_targets") or {}
    if targets and plan["created"] not in {p["plan"] for p in read_jsonl(paths.plan_targets)}:
        append_jsonl(paths.plan_targets, {"plan": plan["created"], "targets": targets})


def fetch_fills(client, paths: Paths) -> list[dict]:
    """Every trade the broker has made for the account, oldest first. Saved ones aren't asked for
    again."""
    saved = read_jsonl(paths.fills)
    known = {f["id"] for f in saved}
    token = saved[-1]["id"] if saved else None
    while True:
        query = {"direction": "asc", "page_size": 100, **({"page_token": token} if token else {})}
        page = client.get("/account/activities/FILL", query)
        for a in page:
            if a["id"] in known:
                continue
            fill = {
                "id": a["id"],
                "ts": a["transaction_time"],
                "symbol": a["symbol"],
                "side": "buy" if a["side"] == "buy" else "sell",
                "qty": float(a["qty"]),
                "price": float(a["price"]),
            }
            known.add(a["id"])
            saved.append(fill)
            append_jsonl(paths.fills, fill)
        if len(page) < 100:
            return sorted(saved, key=lambda f: _time(f["ts"]))
        token = page[-1]["id"]


def sales(fills: list[dict]) -> list[dict]:
    """Each sale with its profit, against the average price paid so far."""
    held: dict[str, tuple[float, float]] = {}  # stock -> (shares, average price)
    out = []
    for f in fills:
        qty, average = held.get(f["symbol"], (0.0, 0.0))
        if f["side"] == "buy":
            total = qty + f["qty"]
            held[f["symbol"]] = (total, (qty * average + f["qty"] * f["price"]) / total)
        elif qty > 0:
            sold = min(f["qty"], qty)
            left = qty - sold
            held[f["symbol"]] = (left, average) if left > 1e-6 else (0.0, 0.0)
            profit = sold * (f["price"] - average)
            out.append({"ts": f["ts"], "symbol": f["symbol"], "profit": profit})
    return out


def sellers(symbol: str, before: Targets, after: Targets) -> dict[str, float]:
    """{strategy: its part of a sale, adding up to 1}: those that wanted less of the stock than
    before, or everyone who had it if none did."""
    had = {n: t[symbol] for n, t in before.items() if t.get(symbol, 0) > 0}
    less = {n: w - after.get(n, {}).get(symbol, 0) for n, w in had.items()}
    less = {n: d for n, d in less.items() if d > 1e-9} or had
    total = sum(less.values())
    return {n: d / total for n, d in less.items()}


def by_strategy(fills: list[dict], paths: Paths) -> list[dict]:
    """[{ts, strategy, symbol, profit}] for every sale that can be traced to a strategy."""
    targets = {p["plan"]: p["targets"] for p in read_jsonl(paths.plan_targets)}
    sent = [(_time(p["ts"]), targets.get(p["plan"])) for p in read_jsonl(paths.sent_plans)]
    out = []
    for sale in sales(fills):
        done = [t for when, t in sent if when <= _time(sale["ts"])]
        if len(done) < 2 or done[-2] is None or done[-1] is None:
            continue
        for name, part in sellers(sale["symbol"], done[-2], done[-1]).items():
            out.append({**sale, "strategy": name, "profit": sale["profit"] * part})
    return out


def _time(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def main() -> int:
    """Read the trades and fill in the saved dashboard data, without a daily run."""
    from trading.core.alpaca_paper import paper_client
    from trading.core.history import apply_real_results

    paths = Paths()
    fetch_fills(paper_client("stocks"), paths)
    path = paths.site / "strategies.json"
    history = json.loads(path.read_text("utf-8"))
    apply_real_results(paths.site, paths, history["strategies"])
    path.write_text(json.dumps(history, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
