"""Plan paper orders from the approved strategies, and optionally send them.

Run it with `uv run python -m trading.stocks.plan_orders`, plus:

--synthetic          made-up account and bars, no network
(nothing)            reads your Alpaca paper account, sends nothing
--submit             sends the plan to the paper account
--allocation FILE    use the strategy weights in runs/stocks/allocation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from trading.core.paths import Paths
from trading.core.realized import fetch_fills, save_targets
from trading.core.wash import guard, read_orders
from trading.stocks.engine.data import DEFAULT_SYMBOLS, load_bars, real_prices, synthetic_universe
from trading.stocks.planner import capped_strategy_targets, plan_orders, target_weights
from trading.stocks.risk import RiskLimits
from trading.stocks.signals import latest_signals

PATHS = Paths(desk="stocks")
PLAN_FILE = PATHS.runs / "order_plan.json"
EQUITY_LOG = PATHS.equity_log
ACCOUNT_FILE = PATHS.site / "account.json"
OWNERS_FILE = PATHS.site / "owners.json"


def save_owners(plan_file: Path = PLAN_FILE, out: Path = OWNERS_FILE) -> bool:
    """Record which strategies own the account's stocks, before a new plan replaces the old one.

    The account holds what the last sent plan bought, so each stock belongs to the strategies
    that plan bought it for, in proportion to their slices. The dashboard splits each real
    position this way. Returns whether owners were written.
    """
    from trading.stocks.send_orders import sent_ids

    if not plan_file.exists():
        return False
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    targets = plan.get("strategy_targets") or {}
    if plan.get("synthetic") or not targets or plan.get("created") not in sent_ids():
        return False
    save_targets(plan, PATHS)
    owners: dict[str, dict[str, float]] = {}
    for name, slices in targets.items():
        for sym, w in slices.items():
            if w > 0:
                owners.setdefault(sym, {})[name] = w
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"plan": plan["created"], "owners": dict(sorted(owners.items()))}
    out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--synthetic", action="store_true", help="made-up account and bars")
    parser.add_argument("--approved", default=str(PATHS.approved))
    parser.add_argument(
        "--equity", type=float, default=100_000.0, help="account value for --synthetic"
    )
    parser.add_argument("--submit", action="store_true", help="send the orders (paper account)")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    parser.add_argument(
        "--allocation", default=None, help="JSON file with the allocator's strategy weights"
    )
    parser.add_argument(
        "--log-equity", action="store_true", help="append the paper account value to runs/"
    )
    args = parser.parse_args(argv)
    if args.submit and args.synthetic:
        parser.error("--submit can't be used with --synthetic")

    client = None
    avg_cost = {}
    tradable = fractionable = None
    waiting = set()
    if args.synthetic:
        bars = synthetic_universe()
        equity, last_equity, positions = args.equity, args.equity, {}
        fractionable = set(bars)
    else:
        from trading.core.alpaca_paper import (
            account_snapshot,
            paper_client,
            read_account,
            tradable_symbols,
            waiting_symbols,
        )

        bars = load_bars(DEFAULT_SYMBOLS, refresh=True)
        client = paper_client()
        account = read_account(client)
        equity, last_equity, positions = account.equity, account.last_equity, account.positions
        avg_cost = account.avg_cost
        waiting = waiting_symbols(client)
        print(f"Paper account: equity ${equity:,.2f}, {len(positions)} open positions")
        try:
            tradable, fractionable = tradable_symbols(client, bars)
            print(f"{len(fractionable)} of {len(bars)} stocks can be bought in fractions")
        except Exception as exc:  # whole shares only if the broker can't say
            print(f"Couldn't read which stocks the broker trades ({exc}); whole shares only")
        if args.log_equity:
            EQUITY_LOG.parent.mkdir(parents=True, exist_ok=True)
            with EQUITY_LOG.open("a", encoding="utf-8") as f:
                entry = {
                    "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                    "equity": round(equity, 2),
                    "positions": len(positions),
                }
                f.write(json.dumps(entry) + "\n")
            fetch_fills(client, PATHS)
            if save_owners():
                print(f"Stock owners saved to {OWNERS_FILE} from the last sent plan")
            ACCOUNT_FILE.parent.mkdir(parents=True, exist_ok=True)
            ACCOUNT_FILE.write_text(
                json.dumps(account_snapshot(client), indent=1) + "\n", encoding="utf-8"
            )

    symbols = sorted(bars)
    limits = RiskLimits()
    signals, notes = latest_signals(Path(args.approved), bars, tradable or None)
    strategy_weights = None
    if args.allocation:
        strategy_weights = json.loads(Path(args.allocation).read_text(encoding="utf-8"))["weights"]
        print(f"Strategy weights: {strategy_weights or 'none (all cash)'}")
    weights = target_weights(signals, symbols, limits, strategy_weights)
    per_strategy = capped_strategy_targets(signals, symbols, limits, strategy_weights)
    if args.synthetic:
        prices = {s: float(df["close"].iloc[-1]) for s, df in bars.items()}
    else:
        prices = real_prices(bars)
    wash_blocked, recent_buys = guard(read_orders(PATHS.orders))
    plan = plan_orders(
        equity=equity,
        last_equity=last_equity,
        positions=positions,
        prices=prices,
        weights=weights,
        limits=limits,
        avg_cost=avg_cost,
        wash_blocked=wash_blocked,
        recent_buys=recent_buys,
        fractionable=fractionable,
        waiting=waiting,
    )
    plan.strategy_targets = {
        name: {sym: round(w, 5) for sym, w in sorted(t.items())} for name, t in per_strategy.items()
    }
    plan.notes = notes + plan.notes
    plan.created = datetime.now(UTC).isoformat(timespec="seconds")
    plan.synthetic = args.synthetic
    plan.account = {"equity": round(equity, 2), "positions": positions}

    print(f"Approved strategies used: {', '.join(signals) or 'none'}")
    for name, sig in signals.items():
        held = sorted(sym for sym, v in sig.items() if v > 0)
        share = "" if strategy_weights is None else f" ({strategy_weights.get(name, 0.0):.0%})"
        print(f"  {name}{share} wants to hold today: {', '.join(held) or 'nothing'}")
    if plan.blocked:
        print(f"No orders: {plan.blocked}")
    for note in plan.notes:
        print(f"Note: {note}")
    for o in plan.orders:
        print(f"{o.side.upper():4} {o.qty:>9g} {o.symbol:<6} ~${o.est_value:>10,.2f}  {o.reason}")
    if not plan.orders and not plan.blocked:
        print("No orders needed.")
    PLAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    PLAN_FILE.write_text(json.dumps(plan.as_dict(), indent=2), encoding="utf-8")
    print(f"\nPlan written to {PLAN_FILE}.")

    if not args.submit or not plan.orders:
        print("Nothing was sent.")
        return 0
    if not args.yes:
        answer = input(f"Send these {len(plan.orders)} orders to your Alpaca PAPER account? [y/N] ")
        if answer.strip().lower() not in {"y", "yes"}:
            print("Nothing was sent.")
            return 0
    from trading.stocks.orders import submit

    results = submit(plan, client)
    ok = sum(r["ok"] for r in results)
    print(f"Sent {ok} of {len(results)} orders. Alpaca's answers are in runs/stocks/orders.jsonl.")
    for r in results:
        if not r["ok"]:
            print(f"  {r['side']} {r['qty']} {r['symbol']} failed: {r['error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
