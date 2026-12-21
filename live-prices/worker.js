// Live prices for the dashboard: a Cloudflare Worker that reads the Alpaca PAPER account.
//
// The Alpaca keys live here as the Worker's secrets (ALPACA_API_KEY, ALPACA_SECRET_KEY), so
// they never reach the public page. This code only ever sends GET /v2/account and
// GET /v2/positions to the paper API: it can't place, change or cancel orders.
//
// GET /account answers with the same shape as site/data/account.json (no keys, no account
// number), with prices that are seconds old. Answers are reused for 15 seconds, so a busy
// page can't hit Alpaca's rate limit.

const ALPACA = "https://paper-api.alpaca.markets";
const ALLOWED_ORIGINS = ["https://joshtopher.github.io", "http://localhost:8000"];
const REUSE_MS = 15_000;

let last = { at: 0, body: null };

const num = (x, n = 4) => {
  const v = Number.parseFloat(x);
  return Number.isFinite(v) ? Number(v.toFixed(n)) : null;
};

async function alpaca(env, path) {
  const res = await fetch(`${ALPACA}${path}`, {
    method: "GET",
    headers: {
      "APCA-API-KEY-ID": env.ALPACA_API_KEY,
      "APCA-API-SECRET-KEY": env.ALPACA_SECRET_KEY,
    },
  });
  if (!res.ok) throw new Error(`Alpaca answered ${res.status} for ${path}`);
  return res.json();
}

async function snapshot(env) {
  const [account, positions] = await Promise.all([
    alpaca(env, "/v2/account"),
    alpaca(env, "/v2/positions"),
  ]);
  return {
    updated: new Date().toISOString().replace(/\.\d+Z$/, "+00:00"),
    source: "live",
    equity: num(account.equity, 2),
    last_equity: num(account.last_equity, 2),
    cash: num(account.cash, 2),
    positions: positions
      .map((p) => ({
        symbol: p.symbol,
        qty: num(p.qty, 6),
        avg_entry_price: num(p.avg_entry_price),
        current_price: num(p.current_price),
        market_value: num(p.market_value, 2),
        cost_basis: num(p.cost_basis, 2),
        unrealized_pl: num(p.unrealized_pl, 2),
        unrealized_plpc: num(p.unrealized_plpc, 5),
      }))
      .sort((a, b) => a.symbol.localeCompare(b.symbol)),
  };
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get("Origin") || "";
    const headers = {
      "Access-Control-Allow-Origin": ALLOWED_ORIGINS.includes(origin) ? origin : ALLOWED_ORIGINS[0],
      "Access-Control-Allow-Methods": "GET",
      Vary: "Origin",
    };
    if (request.method === "OPTIONS") return new Response(null, { headers });
    if (request.method !== "GET") return new Response("Only GET.", { status: 405, headers });
    if (new URL(request.url).pathname !== "/account") {
      return new Response("Not found. Try /account.", { status: 404, headers });
    }
    if (!env.ALPACA_API_KEY || !env.ALPACA_SECRET_KEY) {
      return new Response("Add the ALPACA_API_KEY and ALPACA_SECRET_KEY secrets.", { status: 500, headers });
    }
    try {
      if (!last.body || Date.now() - last.at > REUSE_MS) {
        last = { at: Date.now(), body: JSON.stringify(await snapshot(env)) };
      }
      return new Response(last.body, {
        headers: { ...headers, "Content-Type": "application/json", "Cache-Control": "no-store" },
      });
    } catch (err) {
      return new Response(String(err.message || err), { status: 502, headers });
    }
  },
};
