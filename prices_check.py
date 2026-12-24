"""Score every saved stock strategy on: raw prices as today, split-adjusted, all exchanges from
2018, and that with dividends too."""
import json, time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from trading.core import duplicates
from trading.core.metrics import split_index
from trading.stocks.desk import DESK
from trading.stocks.engine import data as D

START = datetime(2018, 1, 1, tzinfo=UTC)
SETS = {"raw_iex": ("raw", "iex"), "split_iex": ("split", "iex"), "split_sip": ("split", "sip"), "all_sip": ("all", "sip")}


def get(adj, feed):
    out = {}
    syms = list(D.DEFAULT_SYMBOLS)
    for i in range(0, len(syms), 20):
        df = D._client().get_stock_bars(StockBarsRequest(symbol_or_symbols=syms[i:i+20], timeframe=TimeFrame.Day,
            start=START, end=D._bars_end(None), adjustment=Adjustment(adj), feed=DataFeed(feed))).df
        for s, g in df.groupby(level=0):
            out[s] = D._by_date(g)[D.COLUMNS].astype(float)
    return out


BARS = {}


def one(job):
    name, path, which = job
    bars = BARS[which]
    t = time.time()
    ev = DESK.evaluate(Path(path).read_text(), bars)
    if not ev.ok:
        return name, which, {"stage": ev.stage, "error": ev.error[-300:]}
    train, hold = DESK.split(bars)
    r = {"train": DESK.backtest(ev.positions, bars, period=train).as_dict(),
         "holdout": DESK.backtest(ev.positions, bars, period=hold).as_dict(), "s": round(time.time() - t, 1)}
    if train[0] < pd.Timestamp("2020-07-01"):
        r["train_2020"] = DESK.backtest(ev.positions, bars, period=train[train >= "2020-07-27"]).as_dict()
    r["last"] = {s: float(p.iloc[-1]) for s, p in ev.positions.items() if p.iloc[-1] > 0}
    return name, which, r


def main():
    out = {"sets": {}, "strategies": {}}
    for k, (a, f) in SETS.items():
        BARS[k] = get(a, f)
        b = BARS[k]
        idx = b["SPY"].index
        train, hold = split_index(idx, 126)
        out["sets"][k] = {"symbols": len(b), "days": len(idx), "first": str(idx[0]), "last": str(idx[-1]), "exam_start": str(hold[0]),
            "odd": {s: [len(d), str(d.index[0].date()), str(d.index[-1].date()), int((~d.index.isin(idx)).sum())] for s, d in b.items() if not d.index.equals(idx)},
            "hold_train": DESK.benchmark(b, train).as_dict(), "hold_exam": DESK.benchmark(b, hold).as_dict(),
            "last_close": {s: float(d["close"].iloc[-1]) for s, d in b.items()}}
        print(k, {x: v for x, v in out["sets"][k].items() if x != "last_close"}, flush=True)
    # every day where raw and adjusted daily moves disagree by over 2 points
    diffs = []
    for s in BARS["raw_iex"]:
        x, y = BARS["raw_iex"][s]["close"].pct_change(), BARS["split_iex"][s]["close"].pct_change()
        for d in x.index[(x - y).abs() > 0.02]:
            diffs.append([s, str(d.date()), round(float(x[d]), 3), round(float(y[d]), 3)])
        z, w = BARS["split_sip"][s]["close"].pct_change(), BARS["all_sip"][s]["close"].pct_change()
        for d in z.index[(z - w).abs() > 0.02]:
            diffs.append([s, str(d.date()), "spin/div", round(float(z[d]), 3), round(float(w[d]), 3)])
    out["diffs"] = diffs
    jobs = []
    for folder in ("approved", "benched", "retired", "candidates"):
        for f in sorted(Path(f"trading/stocks/strategies/{folder}").glob("*.py")):
            out["strategies"][f.stem] = {"folder": folder}
            jobs += [(f.stem, str(f), k) for k in SETS]
    with ProcessPoolExecutor(4) as ex:
        for name, which, r in ex.map(one, jobs, chunksize=1):
            out["strategies"][name][which] = r
            print(name, which, r.get("train", r), r.get("holdout"), flush=True)
    Path("prices_check.json").write_text(json.dumps(out, indent=1))


main()
