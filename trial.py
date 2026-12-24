"""Time each step on real prices and show what the two sample strategies do."""
import sys, time
from collections import Counter
from pathlib import Path
from trading.options import daily_loop
from trading.options.desk import DESK
t0=time.time()
def say(*a): print(f"[{time.time()-t0:7.1f}s]",*a,flush=True)
m=daily_loop.load_data(False); say("loaded", m.quotes.client.calls,"calls")
print({s:str(d.date()) for s,d in m.first.items() if d>m.days()[0]}); print(m.iv.describe().T[["count","mean","min","max"]].round(3).to_string())
print({s:len(e) for s,e in m.expiries.items()})
tr,ho=DESK.split(m); print("benchmark",DESK.benchmark(m,ho),DESK.benchmark(m,tr))
import re
base=Path("trading/options/strategies/baselines")
for name,sub in [("morning_strength",None),("calm_condor",None),("calm_condor",("iron_condor","bull_put_spread")),("calm_condor",("iron_condor","covered_call"))]:
    code=(base/f"{name}.py").read_text()
    if sub: code=code.replace(*sub)
    e=DESK.evaluate(code,m); say(name,sub,e.ok,e.stage,e.error)
    if not e.ok: continue
    c=m.quotes.client.calls; s=DESK.simulate(e.positions,m); say("simulated",m.quotes.client.calls-c,"calls","skipped",s.skipped)
    print("train",DESK.backtest(e.positions,m,period=tr)); print("holdout",DESK.backtest(e.positions,m,period=ho))
    print(Counter(t.symbol for t in s.trades)); 
    for t in s.trades[:3]+s.trades[-2:]: print(t.symbol,[x.symbol for x in t.contracts],t.opened,t.closed,t.qty,[round(x,2) for x in t.fills_in],[round(x,2) for x in t.fills_out],round(t.stock_in,2),round(t.stock_out,2))
