"""Talk to an Alpaca PAPER account. Each desk has its own account and keys.

The client is always created with paper=True. There is no switch for live trading.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import UTC, datetime

# The names of each desk's keys, in .env or as secrets.
KEYS = {
    "stocks": ("ALPACA_API_KEY", "ALPACA_SECRET_KEY"),
    "options": ("ALPACA_OPTIONS_API_KEY", "ALPACA_OPTIONS_SECRET_KEY"),
}


@dataclass
class Account:
    equity: float
    last_equity: float
    positions: dict[str, float]
    avg_cost: dict[str, float] = field(default_factory=dict)


def keys(desk: str = "stocks") -> tuple[str, str] | None:
    """The desk's paper key and secret, or None if they aren't set."""
    from dotenv import load_dotenv

    load_dotenv()
    key, secret = (os.getenv(name) for name in KEYS[desk])
    return (key, secret) if key and secret else None


def require_keys(desk: str = "stocks") -> tuple[str, str]:
    found = keys(desk)
    if not found:
        raise RuntimeError("Set {} and {} in .env (paper keys).".format(*KEYS[desk]))
    return found


def paper_client(desk: str = "stocks"):
    from alpaca.trading.client import TradingClient

    return TradingClient(*require_keys(desk), paper=True)


def read_account(client) -> Account:
    account = client.get_account()
    held = client.get_all_positions()
    positions = {p.symbol: float(p.qty) for p in held}
    avg_cost = {p.symbol: float(getattr(p, "avg_entry_price", 0) or 0) for p in held}
    return Account(float(account.equity), float(account.last_equity), positions, avg_cost)


def waiting_symbols(client) -> set[str]:
    """Stocks with an order the broker hasn't filled yet, such as one sent before a holiday."""
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest

    most = 500  # the most the broker lists at once
    waiting = client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=most))
    if len(waiting) >= most:
        raise RuntimeError(f"{most} or more orders are waiting, too many to check")
    return {o.symbol for o in waiting}


def tradable_symbols(client, symbols) -> tuple[set[str], set[str]]:
    """(the symbols the broker trades, the ones of those it sells in fractions of a share)."""
    from alpaca.trading.enums import AssetClass, AssetStatus
    from alpaca.trading.requests import GetAssetsRequest

    wanted = set(symbols)
    assets = client.get_all_assets(
        GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY)
    )
    found = [a for a in assets if a.symbol in wanted and a.tradable]
    return {a.symbol for a in found}, {a.symbol for a in found if a.fractionable}


def _num(x, n=4):
    try:
        return round(float(x), n)
    except (TypeError, ValueError):
        return None


def account_snapshot(client) -> dict:
    """The paper account's value and every stock it holds, for the dashboard.

    Prices are the broker's latest at the time of the run. Nothing here is secret: no keys,
    no account number.
    """
    account = client.get_account()
    positions = []
    for p in client.get_all_positions():
        positions.append(
            {
                "symbol": p.symbol,
                "qty": _num(p.qty, 6),
                "avg_entry_price": _num(p.avg_entry_price),
                "current_price": _num(p.current_price),
                "market_value": _num(p.market_value, 2),
                "cost_basis": _num(p.cost_basis, 2),
                "unrealized_pl": _num(p.unrealized_pl, 2),
                "unrealized_plpc": _num(p.unrealized_plpc, 5),
            }
        )
    return {
        "updated": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "daily run",
        "equity": _num(account.equity, 2),
        "last_equity": _num(account.last_equity, 2),
        "cash": _num(account.cash, 2),
        "positions": sorted(positions, key=lambda x: x["symbol"]),
    }
