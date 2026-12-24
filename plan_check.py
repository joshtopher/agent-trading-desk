"""The recheck, sleeves and order plan of a nightly run, on the outside data already saved."""
from datetime import UTC, datetime
from trading.core import alpaca_paper
from trading.core.daily import recheck_and_fund
from trading.core.paths import Paths
from trading.stocks import plan_orders
from trading.stocks.desk import DESK
from trading.stocks.engine.data import DEFAULT_SYMBOLS, load_bars

paths = Paths()
bars = load_bars(DEFAULT_SYMBOLS, refresh=True)
equity = alpaca_paper.read_account(alpaca_paper.paper_client()).equity
recheck_and_fund(DESK, bars, paths, equity=equity, roster_cap=8, now=datetime.now(UTC))
plan_orders.main(["--approved", str(paths.approved), "--allocation", str(paths.allocation)])
