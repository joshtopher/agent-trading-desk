"""Read-only: do both paper accounts answer, and are they different ones? Prints no numbers
that identify an account."""
from trading.core import alpaca_paper as a
from trading.options.engine.alpaca_data import AlpacaData, OPTION_CONTRACTS

got = {}
for desk in ("stocks", "options"):
    c = a.paper_client(desk)
    acc = c.get_account()
    got[desk] = acc.id
    print(desk, acc.status, "equity", acc.equity, "cash", acc.cash, "options level", acc.options_trading_level,
          "approved", acc.options_approved_level, "blocked", acc.trading_blocked, "positions", len(c.get_all_positions()))
    print("  market open:", c.get_clock().is_open, "next open", c.get_clock().next_open)
print("different accounts:", got["stocks"] != got["options"])
d = AlpacaData(*a.require_keys("options"))
print("option data:", len(d.get(OPTION_CONTRACTS, underlying_symbols="SPY", limit=5)["option_contracts"]), "contracts read")
