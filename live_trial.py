"""Practice on today's live prices for a few minutes. Has no way to send orders."""
import json, os, time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
import pandas as pd
from trading.options.engine.alpaca_data import AlpacaData, OPTION_QUOTES
from trading.options.live.book import Book
from trading.options.live.broker import PracticeBroker
from trading.options.live.fast_loop import Trader
from trading.options.live.feed import Feed
from trading.options.structures import Contract
t0=time.time()
def say(*a): print(f"[{time.time()-t0:6.1f}s]",*a,flush=True)
data=AlpacaData(os.environ["ALPACA_API_KEY"],os.environ["ALPACA_SECRET_KEY"])
now=datetime.now(UTC); feed=Feed(data,pd.DataFrame()); feed.start_day(now,210); say("started",data.calls,"calls")
HEAD='STRUCTURE = "%s"\nDAYS_TO_EXPIRY = %d\n\n\ndef generate_signals(bars):\n    import pandas as pd\n    m = pd.Series(bars.index.minute, index=bars.index)\n    return ((m %% 4) < 2).astype(float)\n'
codes={k:(HEAD%(k,d)) for k,d in [("long_call",7),("iron_condor",14),("covered_call",20),("bull_put_spread",7)]}
tr=Trader(feed,PracticeBroker(),Book.load(Path("/tmp/practice.json")),codes,{k:12500.0 for k in codes})
for i in range(5):
    now=datetime.now(UTC); ok=feed.refresh(now); log=tr.step(datetime.now(UTC),allowed=ok)
    say("fresh",ok,"took",round((datetime.now(UTC)-now).total_seconds(),1),Counter((e["strategy"],e["what"] if "what" in e else e.get("event"),e.get("detail","")) for e in log))
    for e in log[:3]: print(json.dumps(e)[:400])
    if i==9:
        cs=[]
        for s in feed.symbols:
            px=float(feed._bars[s]["close"].iloc[-1]); ex=sorted(feed.expiries(s))
            for e in (ex[min(2,len(ex)-1)],ex[-1]):
                for off in (1,1.06):
                    k=min(feed.expiries(s)[e],key=lambda k:abs(k-px*off)); cs.append(Contract(s,e,"C",k).symbol)
        now=datetime.now(UTC); ages=[]
        for f in ("indicative",):
            q=data.get(OPTION_QUOTES,symbols=",".join(cs),feed=f)["quotes"]
            ages=pd.Series([(now-pd.Timestamp(v["t"]).to_pydatetime()).total_seconds() for v in q.values()])
            say(len(cs),"asked",len(ages),"ages",ages.describe(percentiles=[.1,.5,.75,.9]).round(1).to_dict())
    time.sleep(max(60-time.time()%60+2,1))
tr.update_values(datetime.now(UTC)); print(json.dumps(tr.status(datetime.now(UTC),stopped=False))[:1500])
