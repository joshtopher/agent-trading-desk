// Live prices for the dashboard: a Cloudflare Worker that reads the Alpaca PAPER accounts.
//
// The Alpaca keys live here as the Worker's secrets, so they never reach the public page. This
// code only ever reads the paper account (its value, positions and recent sales) and the newest
// price of two funds that follow the market: it can't place, change or cancel orders.
//
// GET /account answers for the stock desk, GET /account?desk=options for the options desk (its
// own paper account and keys). The answer has the same shape as site/data/account.json (no
// keys, no account number), with prices that are seconds old. Answers are reused for 15
// seconds, so a busy page can't hit Alpaca's rate limit.

const ALPACA = "https://paper-api.alpaca.markets";
const MARKET = "https://data.alpaca.markets/v2/stocks/trades/latest?symbols=SPY,QQQ&feed=iex";
const ALLOWED_ORIGINS = ["https://joshtopher.github.io", "http://localhost:8000"];
const REUSE_MS = 15_000;
const SALES_DAYS = 4; // covers a long weekend between two daily runs

// Each desk's secrets: [key, secret].
const DESKS = {
  stocks: ["ALPACA_API_KEY", "ALPACA_SECRET_KEY"],
  options: ["ALPACA_OPTIONS_API_KEY", "ALPACA_OPTIONS_SECRET_KEY"],
};

const last = {}; // desk -> { at, body }

const num = (x, n = 4) => {
  const v = Number.parseFloat(x);
  return Number.isFinite(v) ? Number(v.toFixed(n)) : null;
};

async function get(keys, url) {
  const res = await fetch(url, {
    method: "GET",
    headers: {
      "APCA-API-KEY-ID": keys.key,
      "APCA-API-SECRET-KEY": keys.secret,
    },
  });
  if (!res.ok) throw new Error(`Alpaca answered ${res.status} for ${new URL(url).pathname}`);
  return res.json();
}

async function snapshot(keys) {
  const since = new Date(Date.now() - SALES_DAYS * 86_400_000).toISOString();
  const [account, positions, market, trades] = await Promise.all([
    get(keys, `${ALPACA}/v2/account`),
    get(keys, `${ALPACA}/v2/positions`),
    // The page works without these two.
    get(keys, MARKET).catch(() => null),
    get(keys, `${ALPACA}/v2/account/activities/FILL?page_size=100&after=${since}`).catch(() => []),
  ]);
  return {
    updated: new Date().toISOString().replace(/\.\d+Z$/, "+00:00"),
    source: "live",
    equity: num(account.equity, 2),
    last_equity: num(account.last_equity, 2),
    cash: num(account.cash, 2),
    market: market?.trades
      ? Object.fromEntries(Object.entries(market.trades).map(([fund, t]) => [fund, num(t.p)]))
      : null,
    // What was sold since the last daily run, whose profit has left the positions below.
    sales: trades
      .filter((t) => t.side !== "buy")
      .map((t) => ({ ts: t.transaction_time, symbol: t.symbol, qty: num(t.qty, 6), price: num(t.price) })),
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
    const url = new URL(request.url);
    const desk = url.searchParams.get("desk") || "stocks";
    if (url.pathname !== "/account" || !Object.hasOwn(DESKS, desk)) {
      return new Response("Not found. Try /account.", { status: 404, headers });
    }
    const [keyName, secretName] = DESKS[desk];
    const keys = { key: env[keyName], secret: env[secretName] };
    if (!keys.key || !keys.secret) {
      return new Response(`Add the ${keyName} and ${secretName} secrets.`, { status: 503, headers });
    }
    try {
      if (!last[desk] || Date.now() - last[desk].at > REUSE_MS) {
        last[desk] = { at: Date.now(), body: JSON.stringify(await snapshot(keys)) };
      }
      return new Response(last[desk].body, {
        headers: { ...headers, "Content-Type": "application/json", "Cache-Control": "no-store" },
      });
    } catch (err) {
      return new Response(String(err.message || err), { status: 502, headers });
    }
  },
};
