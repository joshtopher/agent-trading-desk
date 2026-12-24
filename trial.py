"""Where do the missing implied volatility days come from? And rerun the samples."""
import time
from collections import Counter
from pathlib import Path
import pandas as pd
from trading.options import daily_loop
from trading.options.desk import DESK
from trading.options.engine import black_scholes as bs, market as mk
from trading.options.engine.alpaca_data import OPTION_BARS
from trading.options.structures import Contract
t0=time.time()
def say(*a): print(f"[{time.time()-t0:7.1f}s]",*a,flush=True)
m=daily_loop.load_data(False); say("loaded")
closes=m.closes(); cl=m.quotes.client
print(m.iv.notna().groupby(m.iv.index.to_period("Q")).mean().round(2).T.to_string())
for s in ("SPY","INTC","DIS"):
    miss=[d for d in m.days() if d>=m.first[s] and pd.isna(m.iv.at[d,s])][::9]
    why=Counter(); shown=0
    for d in miss[:40]:
        px=closes.at[d,s]; mon={e:k for e,k in m.expiries[s].items() if k and mk._is_monthly(e)}
        a={e:abs((pd.Timestamp(e)-d).days-30) for e in mon}; e=min(a,key=a.get); k=min(mon[e],key=lambda k:abs(k-px))
        cs=[Contract(s,e,x,k) for x in "CP"]; day=d.strftime("%Y-%m-%d")
        got=cl.bars(OPTION_BARS,[c.symbol for c in cs],timeframe="1Day",start=day,end=(d+pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
        info=[(c.symbol,[(b["t"],b["c"],b["v"]) for b in got.get(c.symbol,[])],[bs.implied_volatility(c.kind,b["c"],px,k,(pd.Timestamp(e)-d).days) for b in got.get(c.symbol,[])]) for c in cs]
        w="no bar" if not got else "has bar"; why[w]+=1
        if shown<6: print(d.date(),round(px,2),info); shown+=1
    say(s,len(miss)*9,why)
tr,ho=DESK.split(m); print("benchmark",DESK.benchmark(m,ho),DESK.benchmark(m,tr))
base=Path("trading/options/strategies/baselines")
for name in ("morning_strength","calm_condor"):
    e=DESK.evaluate((base/f"{name}.py").read_text(),m); s=DESK.simulate(e.positions,m); say(name,s.skipped)
    print("train",DESK.backtest(e.positions,m,period=tr)); print("holdout",DESK.backtest(e.positions,m,period=ho))
    big=sorted(s.trades,key=lambda t:sum(t.fills_in))
    r=[sum(o*(1 if len(t.fills_in)==1 else 0) for o in t.fills_out)/t.fills_in[0]-1 for t in s.trades if len(t.fills_in)==1 and t.fills_out]
    if r: print("average gain per trade",pd.Series(r).describe().round(3).to_dict())
