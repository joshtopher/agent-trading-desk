"""Training months only: how does each idea do at different position sizes, and what do trades cost?
Never prints anything about the unseen months."""
import time
from collections import Counter
from pathlib import Path
import pandas as pd
from trading.options import daily_loop
from trading.options.desk import DESK
from trading.options.engine import backtest as bt
from trading.options.structures import STRUCTURES
t0=time.time()
m=daily_loop.load_data(False); tr,ho=DESK.split(m); cut=ho[0]
print("train", tr[0].date(), tr[-1].date(), len(tr), "benchmark", DESK.benchmark(m,tr))
files=sorted(Path("trading/options/strategies").glob("*/*.py"))
for f in files:
    if f.stem=="__init__": continue
    e=DESK.evaluate(f.read_text(),m)
    if not e.ok: print(f.stem,e.stage,e.error[:200]); continue
    # Only signals from the training months.
    for k in list(e.positions): e.positions[k]=e.positions[k].where(e.positions[k].index<cut,0.0)
    s=STRUCTURES[e.positions.structure]
    for share in (0.20,0.10,0.05,0.03):
        bt.POSITION_SHARE=share
        sim=bt.simulate(e.positions,m); r=bt.run_backtest(sim,tr)
        gains=[]
        for t in sim.trades:
            if not t.fills_out: continue
            a=bt._cash(s,t,t.fills_in,t.stock_in,opening=True); b=bt._cash(s,t,t.fills_out,t.stock_out,opening=False)
            gains.append((b-a)/(t.needed*t.qty))
        g=pd.Series(gains,dtype=float)
        print(f"[{time.time()-t0:5.0f}s] {f.stem:26s} {e.positions.structure:16s} size {share:.0%} return {r.total_return:+.1%} sharpe {r.sharpe:+.2f} drop {r.max_drawdown:.0%} trades {r.trades} won {(g>0).mean():.0%} avg {g.mean():+.1%} of risk; skipped {sim.skipped if share in (.2,.05) else ''}",flush=True)
