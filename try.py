"""Throwaway: 12 real rounds, then those ideas on shuffled prices. Sends no orders."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from trading.core import pipeline, rounds
from trading.core.paths import Paths, read_jsonl
from trading.stocks import run_round
from trading.stocks.desk import DESK
from trading.stocks.engine import backtest
from trading.stocks.engine.data import DEFAULT_SYMBOLS, load_bars
from trading.stocks.random_check import gates, shuffled
from trading.stocks.strategies.baselines import buy_and_hold

paths = Paths(); bars = load_bars(DEFAULT_SYMBOLS); before = len(read_jsonl(paths.rounds))
from trading.stocks import wild
real = wild._call; drafts = []
def spy(*a, **k):
    r = real(*a, **k); drafts.append(r.data); Path("drafts.json").write_text(json.dumps(drafts, indent=1)); return r
wild._call = spy
propose, review, fix = run_round.make_agents(False, 60, None, paths, bars)
rounds.run_rounds(DESK, bars, 12, propose=propose, review=review, paths=paths, fix=fix)
new = read_jsonl(paths.rounds)[before:]
Path("new.json").write_text(json.dumps(new, indent=1))

DATA = {}
def one(job):
    name, seed = job
    if seed not in DATA:
        b = shuffled(bars, seed); DATA.clear()
        DATA[seed] = b, backtest.daily_returns({s: buy_and_hold.generate_signals(d) for s, d in b.items()}, b)[0]
    return name, seed, gates(pipeline._code(name, paths), *DATA[seed], 100)
ran = [r["name"] for r in new if r["stage"] not in pipeline.EARLY_STAGES]
with ProcessPoolExecutor() as ex:
    out = list(ex.map(one, [(n, s) for s in range(1, 7) for n in ran], chunksize=len(ran)))
Path("lucky.json").write_text(json.dumps(out, indent=1))
