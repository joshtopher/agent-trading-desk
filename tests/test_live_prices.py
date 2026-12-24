"""The price service (live-prices/): it only reads, keeps each desk's keys apart, and the
dashboard finds it through site/data/live.json."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKER = ROOT / "live-prices/worker.js"

HARNESS = """
const calls = [];
globalThis.fetch = async (url, opts) => {
  calls.push({ url, method: opts.method, key: opts.headers["APCA-API-KEY-ID"] });
  const body = url.endsWith("/account")
    ? { equity: "100", last_equity: "99", cash: "10" }
    : url.includes("/trades/latest")
    ? { trades: { SPY: { p: 700.5 }, QQQ: { p: 610 } } }
    : url.includes("/activities/FILL")
    ? [{ side: "sell", symbol: "F", qty: "2", price: "12.5", transaction_time: "2026-12-24" },
       { side: "buy", symbol: "GM", qty: "1", price: "50", transaction_time: "2026-12-24" }]
    : url.includes("/portfolio/history")
    ? url.includes("timeframe=1D")
      ? { timestamp: [1797642000, 1797901200], equity: [null, 100] } // Dec 18, 21 at 8 PM
      : { timestamp: [1798122600, 1798122900], equity: [100, 101] } // Dec 24, 9:30 and 9:35
    : url.includes("/bars")
    ? { bars: { SPY: url.includes("1Day")
        ? [{ t: "2026-12-18T05:00:00Z", c: 700 }, { t: "2026-12-21T05:00:00Z", c: 710 }]
        : [{ t: "2026-12-23T20:55:00Z", c: 720 }, { t: "2026-12-24T14:35:00Z", c: 730 }] } }
    : [{ symbol: "SPY", qty: "1", avg_entry_price: "5", current_price: "6",
         market_value: "6", cost_basis: "5", unrealized_pl: "1", unrealized_plpc: "0.2" }];
  return { ok: true, json: async () => body };
};
const worker = (await import(process.argv[1])).default;
const env = { ALPACA_API_KEY: "stock-key", ALPACA_SECRET_KEY: "s" };
const ask = async (path, env, method = "GET") => {
  const res = await worker.fetch(new Request("https://x.dev" + path, { method }), env);
  return { status: res.status, body: await res.text() };
};
const out = {
  stocks: await ask("/account", env),
  noKeys: await ask("/account?desk=options", env),
  options: await ask("/account?desk=options",
    { ...env, ALPACA_OPTIONS_API_KEY: "option-key", ALPACA_OPTIONS_SECRET_KEY: "s" }),
  history: await ask("/history", env),
  badDesk: await ask("/account?desk=toString", env),
  post: await ask("/account", env, "POST"),
  calls,
};
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_worker_only_reads_and_keeps_desks_apart(tmp_path):
    module = tmp_path / "worker.mjs"
    shutil.copy(WORKER, module)
    run = subprocess.run(
        ["node", "--input-type=module", "-e", HARNESS, module.as_uri()],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(run.stdout)
    assert out["stocks"]["status"] == 200
    assert json.loads(out["stocks"]["body"])["positions"][0]["current_price"] == 6
    assert json.loads(out["stocks"]["body"])["market"] == {"SPY": 700.5, "QQQ": 610}
    assert [s["symbol"] for s in json.loads(out["stocks"]["body"])["sales"]] == ["F"]
    assert "key" not in out["stocks"]["body"]
    assert out["noKeys"]["status"] == 503
    assert out["options"]["status"] == 200
    assert out["badDesk"]["status"] == 404 and out["post"]["status"] == 405
    assert {c["method"] for c in out["calls"]} == {"GET"}
    keys = ["stock-key"] * 4 + ["option-key"] * 4 + ["stock-key"] * 6
    assert [c["key"] for c in out["calls"]] == keys
    read = ("https://paper-api.alpaca.markets/v2/", "https://data.alpaca.markets/v2/stocks/")
    assert all(c["url"].startswith(read) for c in out["calls"])

    # The market's price is the last one known at each of the account's moments.
    past = json.loads(out["history"]["body"])
    assert past["day"] == {
        "t": [1798122600, 1798122900],
        "equity": [100, 101],
        "SPY": [720, 730],
    }
    assert past["days"] == {"t": ["2026-12-21"], "equity": [100], "SPY": [710]}


def test_dashboard_reads_the_address_the_deploy_writes():
    app = (ROOT / "site/app.js").read_text(encoding="utf-8")
    deploy = (ROOT / "live-prices/deploy.py").read_text(encoding="utf-8")
    assert 'daily("../live.json")' in app and "live.url" in app
    assert "site/data/live.json" in deploy and '{"url": base}' in deploy
