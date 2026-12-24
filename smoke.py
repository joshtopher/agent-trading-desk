"""Throwaway: one real change, one real combine, then a tiny pair. 8 to 10 Claude calls."""
import json, random, time
from pathlib import Path
from trading.core.evolve import Idea, Pool, Step
from trading.stocks import evolve_trial as t
from trading.stocks.engine.data import DEFAULT_SYMBOLS, load_bars

out = Path("runs/stocks/evolve"); out.mkdir(parents=True, exist_ok=True)
bars = t.cut(load_bars(DEFAULT_SYMBOLS), t.CHECK_END)
early = t.cut(bars, t.PRACTICE_END); hold = t._hold(early)
real = t.Writer(out / "costs.jsonl"); times = []
patiently = real._patiently
def timed(call):
    s = time.time(); r = patiently(call); times.append(round(time.time() - s)); return r
real._patiently = timed
parents = []
for f in sorted(Path("trading/stocks/strategies/approved").glob("*.py"))[:4]:
    code = f.read_text(); s = time.time(); r = t.score_idea(code, early, hold)
    print(f.stem, r.stage, "tested in", round(time.time() - s), "s", r.result and round(r.result.score, 2))
    if r.result: parents.append(Idea(f.stem, "dips", r.result.score, r.result.ok, (code, r.result.as_dict())))
pool = Pool(groups=["dips"], same=lambda a, b: False, rng=random.Random(1))
bred = []
for step in (Step("change", "dips", tuple(parents[:1])), Step("combine", "dips", tuple(parents[:2]))):
    b = real.breed(step, pool); r = t.score_idea(b.code, early, hold)
    bred.append({"kind": step.kind, "parents": [p.name for p in step.parents], "parent_scores": [p.score for p in step.parents], "name": b.name, "thesis": b.thesis, "change": b.change, "code": b.code, "stage": r.stage, "error": r.error, "result": r.result and r.result.as_dict()})
    (out / "bred.json").write_text(json.dumps(bred, indent=1))
result = t.run_pair(9, bars, real, first=2, calls=3, out=out)
(out / "times.json").write_text(json.dumps({"seconds": times, "calls": real.calls}))
print(json.dumps(result, indent=1), times)
