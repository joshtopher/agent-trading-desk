import json, os, time, urllib.request, urllib.parse, urllib.error
H={"APCA-API-KEY-ID":os.environ["ALPACA_API_KEY"],"APCA-API-SECRET-KEY":os.environ["ALPACA_SECRET_KEY"]}
def get(base,**q):
    u=base+"?"+urllib.parse.urlencode(q); t=time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(u,headers=H),timeout=60) as r:
            d=json.load(r); print("ok",round(time.time()-t,2),"s", dict(r.headers).get("X-Ratelimit-Limit")); return d
    except urllib.error.HTTPError as e:
        print("ERR",e.code,e.read()[:300]); return {}
T="https://paper-api.alpaca.markets/v2/options/contracts"; D="https://data.alpaca.markets"
for st in ("inactive","active"):
    print("contracts",st)
    d=get(T,underlying_symbols="SPY",status=st,expiration_date_gte="2024-03-15",expiration_date_lte="2024-03-15",limit=10000)
    c=d.get("option_contracts") or []; print(len(c), c[:1], sorted({float(x["strike_price"]) for x in c})[:5])
print("contracts 2025 AAPL")
d=get(T,underlying_symbols="AAPL,F",status="inactive",expiration_date_gte="2025-06-01",expiration_date_lte="2025-06-30",limit=10000)
c=d.get("option_contracts") or []; print(len(c), sorted({x["expiration_date"] for x in c}), bool(d.get("next_page_token")))
print("first history")
for sym,day in (("SPY240315C00500000","2024-01-20"),("SPY240315C00500000","2024-02-05"),("AAPL240621C00190000","2024-02-01")):
    b=get(D+"/v1beta1/options/bars",symbols=sym,timeframe="1Day",start=day,end="2024-03-20",limit=1000)
    x=(b.get("bars") or {}).get(sym) or []; print(sym,len(x),x[:1])
print("minute, one day, 3 contracts + a fake one")
b=get(D+"/v1beta1/options/bars",symbols="SPY240315C00510000,SPY240315P00510000,SPY240328C00515000,SPY240315C00510500",timeframe="1Min",start="2024-03-08T14:30:00Z",end="2024-03-08T21:00:00Z",limit=10000)
for k,v in (b.get("bars") or {}).items(): print(k,len(v),v[0])
print("feed param", list((get(D+"/v1beta1/options/bars",symbols="F240621C00012000",timeframe="1Min",start="2024-05-08",end="2024-06-10",limit=10000).get("bars") or {}).items())[0:1].__repr__()[:300])
for feed in ("iex","sip"):
    b=get(D+"/v2/stocks/bars",symbols="F",timeframe="1Min",start="2024-02-01",end="2024-12-01",limit=10000,feed=feed,adjustment="split")
    x=(b.get("bars") or {}).get("F") or []; print(feed,len(x),x[:1],x[-1:],bool(b.get("next_page_token")))
b=get(D+"/v2/stocks/bars",symbols="F,AAPL,SPY",timeframe="1Min",start="2024-03-08T14:30:00Z",end="2024-03-08T21:00:00Z",limit=10000,feed="iex")
print({k:len(v) for k,v in (b.get("bars") or {}).items()})
print("snapshots/quotes")
b=get(D+"/v1beta1/options/snapshots/SPY",feed="indicative",limit=2); print(json.dumps(b)[:700])
b=get(D+"/v2/stocks/bars/latest",symbols="SPY,F",feed="iex"); print(b)
