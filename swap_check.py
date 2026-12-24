import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, date
from pathlib import Path
import pandas as pd
import signalkit
from trading.core import alpaca_paper, duplicates, sources
from trading.core.daily import recheck_and_fund
from trading.core.gate import check_bar
from trading.core.paths import Paths
from trading.stocks import plan_orders
from trading.stocks.desk import DESK
from trading.stocks.engine.data import DEFAULT_SYMBOLS, load_bars, stopped

paths = Paths()
print(signalkit.collect(["wiki", "congress"], sources.COLLECTORS, ["GRMN"], paths.root, date(2018, 1, 1)))
bars = load_bars(DEFAULT_SYMBOLS, refresh=True)
g = bars["GRMN"]
print("GRMN", len(g), g.index[0], g.index[-1], "median $M/day", (g.close * g.volume).tail(250).median() / 1e6,
      "rank by $ volume", (pd.Series({s: (b.close * b.volume).tail(250).median() for s, b in bars.items()}).rank(ascending=False)["GRMN"]))
print("stopped", stopped(bars), "different days", {s: len(b) for s, b in bars.items() if not b.index.equals(bars["SPY"].index)})
client = alpaca_paper.paper_client()
tr, fr = alpaca_paper.tradable_symbols(client, bars)
print("not tradable", set(bars) - tr, "no fractions", set(bars) - fr)
train_idx, hold_idx = DESK.split(bars)
base = DESK.benchmark(bars, hold_idx)

def one(f):
    ev = DESK.evaluate(Path(f).read_text(), bars)
    if not ev.ok: return Path(f).stem, None
    duplicates.save(duplicates.fingerprint(ev.positions, train_idx), paths.fingerprints / f"{Path(f).stem}.npz")
    h = DESK.backtest(ev.positions, bars, period=hold_idx)
    return Path(f).stem, {"after": h.as_dict(), "train": DESK.backtest(ev.positions, bars, period=train_idx).as_dict(), "bar": check_bar(h, base).reasons}

old = json.loads(paths.retest.read_text())
files = [str(f) for d in (paths.approved, paths.benched, paths.retired, paths.candidates) for f in sorted(d.glob("*.py"))]
with ProcessPoolExecutor(4) as ex: new = dict(ex.map(one, files))
for e in old["results"]:
    n = new.get(e["name"])
    if n:
        e["after"], e["train"] = n["after"], n["train"]
old["ts"], old["baseline"] = datetime.now(UTC).isoformat(timespec="seconds"), base.as_dict()
paths.retest.write_text(json.dumps(old, indent=1) + "\n")
print("bar", base.as_dict())
for d in (paths.approved, paths.benched):
    for f in sorted(d.glob("*.py")): print(d.name, f.stem, new[f.stem]["after"]["sharpe"], new[f.stem]["bar"])
equity = alpaca_paper.read_account(client).equity
recheck_and_fund(DESK, bars, paths, equity=equity, roster_cap=8, now=datetime.now(UTC))
plan_orders.main(["--approved", str(paths.approved), "--allocation", str(paths.allocation)])
