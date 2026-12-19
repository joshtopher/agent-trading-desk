"""Plan paper orders from the approved strategies. Sends nothing.

uv run python plan_orders.py --synthetic     # made-up account and bars, no network
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from trading.broker.planner import plan_orders, target_weights
from trading.broker.risk import RiskLimits
from trading.broker.signals import latest_signals
from trading.engine.data import DEFAULT_SYMBOLS, load_bars, synthetic_universe

PLAN_FILE = Path("runs/order_plan.json")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--synthetic", action="store_true", help="made-up account and bars")
    parser.add_argument("--approved", default="trading/strategies/approved")
    parser.add_argument(
        "--equity",
        type=float,
        default=100_000.0,
        help="account value to plan with (until part 2 reads it from Alpaca)",
    )
    args = parser.parse_args(argv)

    bars = synthetic_universe() if args.synthetic else load_bars(DEFAULT_SYMBOLS)
    symbols = sorted(bars)
    limits = RiskLimits()
    signals, notes = latest_signals(Path(args.approved), bars)
    weights = target_weights(signals, symbols, limits)
    prices = {s: float(df["close"].iloc[-1]) for s, df in bars.items()}
    plan = plan_orders(
        equity=args.equity,
        last_equity=args.equity,
        positions={},
        prices=prices,
        weights=weights,
        limits=limits,
    )
    plan.notes = notes + plan.notes

    print(f"Approved strategies used: {', '.join(signals) or 'none'}")
    if plan.blocked:
        print(f"No orders: {plan.blocked}")
    for note in plan.notes:
        print(f"Note: {note}")
    for o in plan.orders:
        print(f"{o.side.upper():4} {o.qty:>6} {o.symbol:<6} ~${o.est_value:>10,.2f}  {o.reason}")
    if not plan.orders and not plan.blocked:
        print("No orders needed.")
    PLAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    PLAN_FILE.write_text(json.dumps(plan.as_dict(), indent=2), encoding="utf-8")
    print(f"\nPlan written to {PLAN_FILE}. Nothing was sent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
