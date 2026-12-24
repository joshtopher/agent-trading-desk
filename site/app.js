// Agent Trading Desk dashboard. Reads data/strategies.json and data/curves/*.json, which the
// live loop writes after each daily run (trading/core/history.py). No build step, no backend.
// The data is read live from the repo's main branch, so a new commit shows up within minutes
// without a deploy; the copy deployed with the site is the fallback.

const main = document.getElementById("main");
const tip = document.getElementById("tip");
const LIVE_DATA = "https://raw.githubusercontent.com/joshtopher/agent-trading-desk/main/site/data/stocks/";
const LOCAL_DATA = "data/stocks/";
let dataBase = LOCAL_DATA;
// GitHub caches these files for a few minutes; a per-minute query string keeps it short.
const fresh = () => `?t=${Math.floor(Date.now() / 60000)}`;
// The paper account with live prices, from a small Cloudflare Worker that keeps the broker
// keys as its secrets (live-prices/worker.js). The "live prices" workflow puts its address in
// data/live.json. With no address: prices from the last daily run (data/account.json).
let liveAccountUrl = "";
const LIVE_EVERY_MS = 30_000;

const STATUS = {
  live: { label: "On the roster", order: 0 },
  probation: { label: "Probation", order: 1 },
  bench: { label: "Bench", order: 2 },
  retired: { label: "Retired", order: 3 },
  rejected: { label: "Rejected", order: 4 },
};

const FAMILY = {
  dip_buying: "Dip buying",
  trend_following: "Trend following",
  time_series_momentum: "Momentum",
  breakout: "Breakout",
  calendar: "Calendar",
  volatility: "Volatility",
  volume: "Volume",
  market_regime: "Market regime",
  other: "Other",
};

const REASON = {
  no_edge: "No better than just holding the stocks",
  too_risky: "Dropped too far at its worst",
  too_few_trades: "Too few trades to judge",
  sandbox: "Its code crashed",
  unsafe_code: "Its code did something unsafe",
  duplicate: "Same trades as an earlier strategy",
  overused_family: "Too many recent ideas of this kind",
  rejected: "The code reviewer said no",
  bar: "Failed the test",
  review: "The code reviewer said no",
};

// Plain meanings for trading words, for readers who have never traded. Each shows in a small
// popup on hover, tap or keyboard focus, and in the "What the words mean" list at the bottom.
// "match" finds the word inside strategy descriptions the agents wrote.
const TERMS = {
  paper: { word: "Paper money", def: "Pretend money in a practice account. Nothing real is bought or sold." },
  share: {
    word: "Share",
    def: "One small piece of a company. The account can also buy part of a share, so a pricey stock still fits.",
  },
  strategy: { word: "Strategy", def: "Rules for when to buy and sell stocks, written as code by an AI agent." },
  roster: { word: "Roster", def: "The strategies allowed to trade right now. 8 at most." },
  gain: { word: "Gain", def: "How much a strategy's money went up or down, in percent." },
  sharpe: {
    word: "Sharpe",
    def: "Return compared to how bumpy the ride was. Higher is better. Above 1 is good.",
    match: /\bsharpe( ratio)?\b/i,
  },
  backtest: {
    word: "Backtest",
    def: "Replaying a strategy on past prices to see how it would have done. The final check uses the last 6 months, which the strategy never saw while it was built.",
    match: /\b(held-out )?backtest(s|ed)?\b|\bheld-out\b/i,
  },
  live: { word: "Live", def: "Trading now on today's prices, still with pretend money." },
  hold: {
    word: "Buy-and-hold",
    def: "Buying the stocks once and keeping them. The bar every strategy has to beat.",
    match: /\bbuy-and-hold\b/i,
  },
  probation: { word: "Probation", def: "A newcomer's trial: it trades a small amount for 2 weeks." },
  bench: { word: "Bench", def: "Still passes the checks but has no spot. Waits for one to open." },
  retired: { word: "Retired", def: "Removed after failing the daily check too often." },
  rejected: { word: "Rejected", def: "Never made the roster." },
  cash: { word: "Cash reserve", def: "Money not given to any strategy." },
  family: { word: "Family", def: "The kind of idea behind a strategy, like buying after a drop." },
  spy: {
    word: "SPY",
    def: "A fund that holds the 500 biggest US companies. People use it to mean 'the whole market'.",
    match: /\bSPY\b/,
  },
  sma: {
    word: "Moving average (SMA)",
    def: "The average price over the last few days, like 200d = last 200 days. Price above its 200-day average usually means a long rise.",
    match: /\b\d+-?d(ay)? SMA\b|\bSMA\b|\bmoving averages?\b/i,
  },
  rsi: {
    word: "RSI",
    def: "A 0 to 100 score of how hard a price moved lately. Low means it just fell a lot.",
    match: /\bRSI\d*\b/i,
  },
  bollinger: {
    word: "Bollinger band",
    def: "A normal range around the recent average price. Falling below it means an unusually big drop.",
    match: /\bbollinger( bands?)?\b/i,
  },
  atr: { word: "ATR", def: "The average size of a stock's daily price swings.", match: /\bATR\b/ },
  volatility: {
    word: "Volatility",
    def: "How much a price jumps around. More jumping means more risk.",
    match: /\b(realized )?vol(atility)?\b/i,
  },
  drawdown: {
    word: "Drawdown",
    def: "The biggest drop from a high point before it recovered.",
    match: /\bdrawdowns?\b/i,
  },
  uptrend: {
    word: "Uptrend",
    def: "A stretch where the price has mostly been rising.",
    match: /\b(long-term )?uptrends?\b/i,
  },
  dip: { word: "Dip", def: "A short drop in price during a longer rise.", match: /\b(dips?|pullbacks?)\b/i },
  meanrevert: {
    word: "Mean reversion",
    def: "The idea that a price that moved a lot tends to move back toward its average.",
    match: /\bmean[- ]rever\w*\b/i,
  },
  momentum: {
    word: "Momentum",
    def: "The idea that prices that have been rising keep rising for a while.",
    match: /\bmomentum\b/i,
  },
  exposure: {
    word: "Exposure",
    def: "How much of the money is in stocks instead of cash.",
    match: /\b(market )?exposure\b/i,
  },
  long: { word: "Long", def: "Owning a stock, so you gain if it goes up.", match: /\blong only\b|\bgo(es)? long\b/i },
  breakout: { word: "Breakout", def: "When a price climbs past its recent high.", match: /\bbreakouts?\b/i },
  timestop: { word: "Time stop", def: "Selling after a set number of days, no matter what.", match: /\btime stop\b/i },
  lookahead: {
    word: "Lookahead",
    def: "A bug where the strategy peeks at future prices. It makes a backtest look better than reality.",
    match: /\blookahead\b/i,
  },
  overfit: {
    word: "Overfitting",
    def: "Tuning rules so closely to past prices that they stop working on new ones.",
    match: /\boverfit\w*\b/i,
  },
};

const defTip = document.getElementById("def");

// A word with a plain meaning that pops up on hover, tap or keyboard focus.
function term(key, text) {
  const t = TERMS[key];
  const node = h("span", {
    class: "term",
    tabindex: "0",
    role: "button",
    "aria-describedby": `def-${key}`,
  }, text || t.word);
  const show = () => {
    defTip.replaceChildren(h("strong", {}, t.word), " ", t.def);
    defTip.hidden = false;
    const box = node.getBoundingClientRect();
    const left = Math.min(window.innerWidth - defTip.offsetWidth - 8, box.left);
    defTip.style.left = `${Math.max(8, left + window.scrollX)}px`;
    defTip.style.top = `${box.bottom + window.scrollY + 6}px`;
  };
  const hide = () => (defTip.hidden = true);
  node.addEventListener("mouseenter", show);
  node.addEventListener("mouseleave", hide);
  node.addEventListener("focus", show);
  node.addEventListener("blur", hide);
  node.addEventListener("keydown", (e) => e.key === "Escape" && hide());
  return node;
}

// Text an agent wrote, with known trading words turned into terms (each word once per block).
function annotate(text) {
  const keys = Object.keys(TERMS).filter((k) => TERMS[k].match);
  const out = [];
  const used = new Set();
  let rest = text;
  while (rest) {
    let best = null;
    for (const k of keys) {
      if (used.has(k)) continue;
      const m = TERMS[k].match.exec(rest);
      if (m && (!best || m.index < best.m.index)) best = { k, m };
    }
    if (!best) {
      out.push(rest);
      break;
    }
    out.push(rest.slice(0, best.m.index), term(best.k, best.m[0]));
    used.add(best.k);
    rest = rest.slice(best.m.index + best.m[0].length);
  }
  return out;
}

function glossary() {
  return h(
    "details",
    { class: "glossary" },
    h("summary", {}, "What the words mean"),
    h(
      "dl",
      {},
      Object.entries(TERMS).flatMap(([k, t]) => [h("dt", {}, t.word), h("dd", { id: `def-${k}` }, t.def)]),
    ),
  );
}

// Company names for the stocks the desk trades. Anything else shows its ticker.
const COMPANY = {
  AAPL: "Apple",
  MSFT: "Microsoft",
  AMZN: "Amazon",
  GOOGL: "Alphabet (Google)",
  META: "Meta (Facebook)",
  NVDA: "Nvidia",
  JPM: "JPMorgan Chase",
  XOM: "ExxonMobil",
  JNJ: "Johnson & Johnson",
  SPY: "S&P 500 fund",
  TSLA: "Tesla",
  V: "Visa",
  MA: "Mastercard",
  UNH: "UnitedHealth",
  HD: "Home Depot",
  PG: "Procter & Gamble",
  KO: "Coca-Cola",
  PEP: "PepsiCo",
  COST: "Costco",
  WMT: "Walmart",
  DIS: "Disney",
  NFLX: "Netflix",
  AMD: "AMD",
  INTC: "Intel",
  CSCO: "Cisco",
  ORCL: "Oracle",
  CRM: "Salesforce",
  ADBE: "Adobe",
  BA: "Boeing",
  CAT: "Caterpillar",
  GS: "Goldman Sachs",
  BAC: "Bank of America",
  WFC: "Wells Fargo",
  CVX: "Chevron",
  PFE: "Pfizer",
  MRK: "Merck",
  ABBV: "AbbVie",
  LLY: "Eli Lilly",
  NKE: "Nike",
  MCD: "McDonald's",
  SBUX: "Starbucks",
  PYPL: "PayPal",
  ETSY: "Etsy",
  ROKU: "Roku",
  LULU: "Lululemon",
  CMG: "Chipotle",
  F: "Ford",
  GM: "General Motors",
  AAL: "American Airlines",
  DAL: "Delta Air Lines",
  CCL: "Carnival",
  EBAY: "eBay",
  TGT: "Target",
  BBY: "Best Buy",
  MU: "Micron",
  QCOM: "Qualcomm",
  TXN: "Texas Instruments",
  AMAT: "Applied Materials",
  SHOP: "Shopify",
  TWLO: "Twilio",
  ZION: "Zions Bank",
  KSS: "Kohl's",
  M: "Macy's",
  HAS: "Hasbro",
  MAT: "Mattel",
  WYNN: "Wynn Resorts",
  MGM: "MGM Resorts",
  EXPE: "Expedia",
  CLX: "Clorox",
  ULTA: "Ulta Beauty",
  DPZ: "Domino's",
  HOG: "Harley-Davidson",
  WHR: "Whirlpool",
  URBN: "Urban Outfitters",
  AEO: "American Eagle",
  ANF: "Abercrombie & Fitch",
  DKS: "Dick's Sporting Goods",
  RL: "Ralph Lauren",
  TPR: "Tapestry (Coach)",
  YELP: "Yelp",
  TRIP: "Tripadvisor",
  LYV: "Live Nation",
  NCLH: "Norwegian Cruise Line",
  RCL: "Royal Caribbean",
  UAL: "United Airlines",
  LUV: "Southwest Airlines",
  JBLU: "JetBlue",
  HLT: "Hilton",
  MAR: "Marriott",
  DRI: "Darden (Olive Garden)",
  TXRH: "Texas Roadhouse",
  WEN: "Wendy's",
  KR: "Kroger",
  DG: "Dollar General",
  DLTR: "Dollar Tree",
  AZO: "AutoZone",
  ORLY: "O'Reilly Auto Parts",
  WSM: "Williams-Sonoma",
  W: "Wayfair",
  CROX: "Crocs",
};

// ---------- the account's real positions ----------

// Strategies share stocks: when two want Chipotle, the account buys it once. Each real
// position is split between the strategies it was bought for, in proportion to each one's
// slice in the plan that bought it (data/owners.json, written by the daily run). Without that
// file, it's split between the strategies that want the stock today (row.positions).
function owners(symbol) {
  const out = [];
  const bought = stockOwners?.owners?.[symbol];
  if (bought) {
    for (const [name, w] of Object.entries(bought)) {
      const row = data.strategies.find((r) => r.name === name && isOnRoster(r));
      if (row && w > 0) out.push({ row, w });
    }
    return out;
  }
  for (const r of data.strategies) {
    if (!isOnRoster(r) || !Array.isArray(r.positions)) continue;
    const p = r.positions.find((x) => x.symbol === symbol);
    if (p && p.value_usd > 0) out.push({ row: r, w: p.value_usd });
  }
  return out;
}

// A strategy's share of each real position.
function slices(row) {
  if (!acct) return null;
  const out = [];
  for (const pos of acct.positions || []) {
    const own = owners(pos.symbol);
    const mine = own.find((o) => o.row === row);
    if (!mine) continue;
    const f = mine.w / own.reduce((t, o) => t + o.w, 0);
    out.push({
      symbol: pos.symbol,
      qty: pos.qty * f,
      paid: pos.cost_basis * f,
      value: pos.market_value * f,
      gain: pos.unrealized_pl * f,
      gain_pct: pos.unrealized_plpc,
      price: pos.current_price,
    });
  }
  return out;
}

function shares(x) {
  if (x === null || x === undefined) return "—";
  return x.toLocaleString("en-US", { maximumFractionDigits: Math.abs(x) < 10 ? 3 : 1 });
}

function signedUsd(x, digits = 0) {
  if (x === null || x === undefined) return "—";
  return `${x > 0.005 ? "+" : ""}${usd(x, digits)}`;
}

function priceNote() {
  const t = new Date(acct.updated);
  const when = t.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
    timeZone: "America/New_York",
  });
  return acct.source === "live"
    ? `Live prices from the broker, updated ${when} New York time.`
    : `Prices from the last daily run, ${when} New York time.`;
}

function stockCell(symbol) {
  return h(
    "th",
    { scope: "row" },
    h("span", { class: "stock" }, COMPANY[symbol] || symbol),
    h("span", { class: "sub" }, symbol === "SPY" ? term("spy", "SPY") : symbol),
  );
}

// Re-drawn in place each time live prices arrive.
let refreshStandings = null;
const liveRender = new WeakMap();
function liveBlock(render) {
  const el = render();
  liveRender.set(el, render);
  el.dataset.live = "";
  return el;
}

function refreshLiveBlocks() {
  if (refreshStandings) refreshStandings();
  for (const el of main.querySelectorAll("[data-live]")) {
    const render = liveRender.get(el);
    if (render) el.replaceWith(liveBlock(render));
  }
}

// A roster strategy's real numbers from its share of the account's stocks: what it paid,
// what that's worth now, the gain, and the cash it hasn't spent yet. Null when the account
// isn't loaded.
function realStats(row) {
  const mine = slices(row);
  if (!mine) return null;
  const paid = mine.reduce((t, m) => t + m.paid, 0);
  const value = mine.reduce((t, m) => t + m.value, 0);
  const gain = mine.reduce((t, m) => t + m.gain, 0);
  // The money it was given: its sleeve less what the sleeve has made or lost.
  const budget = (row.sleeve_usd || 0) - (row.sleeve_profit_usd || 0);
  return {
    paid,
    value,
    gain,
    budget,
    gainPct: budget ? gain / budget : null,
    cash: Math.max(0, (row.sleeve_usd || 0) - paid),
  };
}

// Gain on the stocks it really bought when the account is loaded; else its own-signal gain.
function realGain(row) {
  const st = isOnRoster(row) ? realStats(row) : null;
  return st ? st.gainPct : row.gain_pct;
}

// What a strategy's real stocks have made or lost so far, in dollars.
function profit(row) {
  const st = realStats(row);
  return st ? st.gain : row.sleeve_profit_usd ?? null;
}

const inStocks = (row) => realStats(row)?.value ?? null;
const cashLeft = (row) => realStats(row)?.cash ?? row.sleeve_usd ?? null;

// How many stocks a strategy owns now, or wants if the account isn't loaded.
function stockCount(row) {
  const mine = slices(row);
  if (mine) return mine.length;
  return Array.isArray(row.positions) ? row.positions.length : null;
}

// On phones the Stocks column is hidden, so the count goes under the name instead.
function stocksLine(row) {
  const n = stockCount(row);
  if (n === null) return null;
  return h("span", { class: "sub stocks-inline" }, n ? `${n} ${n === 1 ? "stock" : "stocks"}` : "No stocks");
}

function stocksCell(row) {
  const n = stockCount(row);
  return h("td", { class: `n wide${n === 0 ? " t-flat" : ""}` }, n === null ? "—" : String(n));
}

const moneyHead = () => [
  h("th", { class: "n", scope: "col" }, term("share", "Shares")),
  h("th", { class: "n wide", scope: "col" }, "Paid"),
  h("th", { class: "n", scope: "col" }, "Worth now"),
  h("th", { class: "n", scope: "col" }, term("gain")),
];

const moneyCells = (qty, paid, value, gain, gainPct) => [
  h("td", { class: "n" }, shares(qty)),
  h("td", { class: "n wide" }, usd(paid)),
  h("td", { class: "n" }, usd(value)),
  h(
    "td",
    { class: `n t-${tone(gainPct)}` },
    h("span", { class: "gain-usd" }, signedUsd(gain, gain !== null && Math.abs(gain) < 100 ? 2 : 0)),
    h("span", { class: "sub" }, pct(gainPct, 2)),
  ),
];

// On a strategy's page: its share of the account's real positions, and what it still wants.
function positionsBlock(row) {
  const block = h("section", { class: "holdings" }, h("h2", {}, "Stocks it owns"));
  const wanted = Array.isArray(row.positions) ? row.positions.map((p) => p.symbol) : [];
  const mine = slices(row);
  if (!mine) {
    block.append(h("p", { class: "note" }, "Shows after the next daily run."));
    return block;
  }
  const notYet = wanted.filter((sym) => !mine.some((m) => m.symbol === sym));
  const wantsLine = notYet.length
    ? h(
        "p",
        { class: "note" },
        `Wants to buy at the next trade: ${notYet.map((sym) => COMPANY[sym] || sym).join(", ")}.`,
      )
    : null;
  if (!mine.length) {
    block.append(
      h("p", { class: "note" }, notYet.length ? "Nothing yet." : "Nothing right now. It's waiting for its next buy signal."),
      ...(wantsLine ? [wantsLine] : []),
    );
    return block;
  }
  const paid = mine.reduce((t, m) => t + m.paid, 0);
  const value = mine.reduce((t, m) => t + m.value, 0);
  const gain = mine.reduce((t, m) => t + m.gain, 0);
  const cash = (row.sleeve_usd || 0) - paid;
  block.append(
    h(
      "p",
      { class: "note" },
      "Its share of the practice account's stocks. When strategies want the same stock, they split it. ",
      priceNote(),
    ),
    h(
      "div",
      { class: "scroll" },
      h(
        "table",
        { class: "table" },
        h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Stock"), moneyHead())),
        h(
          "tbody",
          {},
          mine.map((m) => h("tr", {}, stockCell(m.symbol), moneyCells(m.qty, m.paid, m.value, m.gain, m.gain_pct))),
          h(
            "tr",
            { class: "total" },
            h("th", { scope: "row" }, h("span", { class: "stock" }, "Total")),
            moneyCells(null, paid, value, gain, paid ? gain / paid : null),
          ),
          cash > 0.5
            ? h(
                "tr",
                {},
                h("th", { scope: "row" }, h("span", { class: "stock" }, "Cash"), h("span", { class: "sub" }, "Not in stocks yet")),
                h("td", {}),
                h("td", { class: "n wide" }),
                h("td", { class: "n" }, usd(cash)),
                h("td", {}),
              )
            : null,
        ),
      ),
    ),
    ...(wantsLine ? [wantsLine] : []),
  );
  return block;
}

// Standings sorts: each puts the "best" first. Gain ties (common early on) fall back to Sharpe.
const desc = (f) => (a, b) => (f(b) ?? -Infinity) - (f(a) ?? -Infinity);
const bySharpe = desc((r) => r.sharpe_today);
const SORTS = {
  gain: (a, b) => desc(realGain)(a, b) || bySharpe(a, b),
  sharpe: (a, b) => bySharpe(a, b) || desc((r) => r.gain_pct)(a, b),
  stocks: (a, b) => desc(stockCount)(a, b) || SORTS.gain(a, b),
  money: (a, b) => desc(inStocks)(a, b) || SORTS.gain(a, b),
  cash: (a, b) => desc(cashLeft)(a, b) || SORTS.gain(a, b),
  profit: (a, b) => desc(profit)(a, b) || SORTS.gain(a, b),
  joined: (a, b) => (b.start || "").localeCompare(a.start || "") || SORTS.gain(a, b),
};
let rosterSort = { key: "gain", dir: -1 };

let data = null;
// The paper account's real positions: {source: "live" | "daily run", updated, equity, cash,
// positions: [{symbol, qty, avg_entry_price, current_price, market_value, cost_basis,
// unrealized_pl, unrealized_plpc}]}.
let acct = null;
// {plan, owners: {symbol: {strategy: weight}}}: who each stock was bought for.
let stockOwners = null;
const curveCache = new Map();

// ---------- helpers ----------

function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const svgNS = "http://www.w3.org/2000/svg";
function s(tag, attrs = {}) {
  const node = document.createElementNS(svgNS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

const words = (name) => name.replace(/_/g, " ");
const sentence = (t) => t.charAt(0).toUpperCase() + t.slice(1);
const family = (f) => FAMILY[f] || (f ? sentence(words(f)) : "Other");
const statusLabel = (st) => STATUS[st]?.label || st;
const isOnRoster = (row) => row.status === "live" || row.status === "probation";

function pct(x, digits = 1) {
  if (x === null || x === undefined) return "—";
  const v = x * 100;
  const half = 0.5 / 10 ** digits; // below this it rounds to zero: no sign
  const sign = v >= half ? "+" : v <= -half ? "−" : "";
  return `${sign}${Math.abs(v).toFixed(digits)}%`;
}

function usd(x, digits = 0) {
  if (x === null || x === undefined) return "—";
  const sign = x < 0 ? "−" : "";
  return `${sign}$${Math.abs(x).toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

const num = (x, digits = 2) =>
  x === null || x === undefined ? "—" : x.toFixed(digits).replace(/^-(?=.*[1-9])/, "−").replace(/^-/, "");

function tone(x) {
  if (x === null || x === undefined || Math.abs(x) < 0.0005) return "flat";
  return x > 0 ? "up" : "down";
}

function day(iso) {
  if (!iso || !/^\d{4}-\d{2}-\d{2}/.test(iso)) return iso || "—";
  const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, d)).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  });
}

function reasonText(row) {
  const code = (row.reason || "").split(":")[0].trim();
  if (row.status === "rejected" && row.stage === "review" && code === "no_edge") {
    return "Code reviewer: no real advantage";
  }
  if (row.status === "rejected" && row.stage === "bar" && row.notes?.startsWith("no_edge:")) {
    const m = /Sharpe (-?[\d.]+) is not above buy-and-hold's (-?[\d.]+)/.exec(row.notes);
    if (m) return `Sharpe ${num(+m[1])}; just holding got ${num(+m[2])}`;
  }
  // Reasons written by the re-test read like "Re-test: misses the bar: no_edge"; swap the codes
  // for plain words.
  const raw = REASON[code] || row.reason || REASON[row.stage] || "";
  const text = raw
    .replace(/misses the bar/gi, "failed the test")
    .replace(/\b[a-z]+(?:_[a-z]+)+\b/g, (c) => (REASON[c] ? REASON[c].toLowerCase() : c.replace(/_/g, " ")));
  return text.charAt(0).toUpperCase() + text.slice(1);
}

// Decimal places that show a percent axis step exactly (2.5% needs one, 2% none).
function stepDigits(step) {
  const v = step * 100;
  const exact = (x) => Math.abs(x - Math.round(x)) < 1e-9;
  return exact(v) ? 0 : exact(v * 10) ? 1 : 2;
}

// Round axis steps to 1, 2, 2.5 or 5 times a power of ten.
function niceStep(range, count) {
  const raw = range / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const f = raw / mag;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * mag;
}

// The big number on a strategy's page: its real gain once it owns stocks.
function bigGain(row) {
  const st = isOnRoster(row) ? realStats(row) : null;
  if (st && !st.paid) return h("span", { class: "big-cap" }, "No stocks yet");
  if (st && !st.budget) return h("span", { class: "big-cap" }, "No result");
  const g = st ? st.gainPct : row.gain_pct;
  if (g === null || g === undefined) return h("span", { class: "big-cap" }, "No result");
  return [
    h("span", { class: `big-n t-${tone(g)}` }, pct(g, st ? 2 : 1)),
    h("span", { class: "big-cap" }, st ? `on the ${usd(st.budget)} it was given` : gainCaption(row)),
  ];
}

function gainCaption(row) {
  if (row.gain_source === "live") return `since joining, ${day(row.start)}`;
  if (row.gain_source === "backtest") return "in its backtest";
  return "";
}

async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return res.json();
}

async function curve(row, kind) {
  if (Array.isArray(row.curves) && !row.curves.includes(kind)) return null;
  const name = row.name;
  const key = `${name}.${kind}`;
  if (!curveCache.has(key)) {
    curveCache.set(
      key,
      getJSON(`${dataBase}curves/${encodeURIComponent(key)}.json${dataBase === LIVE_DATA ? fresh() : ""}`).catch(() => null),
    );
  }
  const c = await curveCache.get(key);
  return c && c.dates && c.dates.length ? c : null;
}

function strategyLink(row, cls = "name") {
  return h("a", { class: cls, href: `#/s/${encodeURIComponent(row.name)}` }, words(row.name));
}

function statusTag(row) {
  return h("span", { class: `status status-${row.status}` }, statusLabel(row.status));
}

// ---------- chart ----------

// A single-series line chart with a zero line, a hover crosshair and a table view.
function lineChart({ dates, values, format, label, baseline = null, maxWidth = 720 }) {
  const W = Math.round(Math.min(maxWidth, Math.max(320, main.clientWidth || 720)));
  const H = W < 500 ? 200 : 240;
  const pad = { t: 16, r: 16, b: 28, l: 64 };
  const lo = Math.min(...values, baseline ?? Infinity);
  const hi = Math.max(...values, baseline ?? -Infinity);
  const span = hi - lo || Math.abs(hi) * 0.02 || 0.01;
  const step = niceStep(span, 3);
  const y0 = Math.floor((lo - span * 0.04) / step) * step;
  const y1 = Math.ceil((hi + span * 0.04) / step) * step;
  const x = (i) => pad.l + (i / Math.max(values.length - 1, 1)) * (W - pad.l - pad.r);
  const y = (v) => pad.t + (1 - (v - y0) / (y1 - y0)) * (H - pad.t - pad.b);

  const svg = s("svg", {
    viewBox: `0 0 ${W} ${H}`,
    class: "chart",
    role: "img",
    "aria-label": `${label}, ${day(dates[0])} to ${day(dates.at(-1))}: from ${format(
      values[0],
    )} to ${format(values.at(-1))}`,
  });

  for (let k = 0; y0 + k * step <= y1 + step / 2; k++) {
    const v = y0 + k * step;
    svg.append(s("line", { x1: pad.l, x2: W - pad.r, y1: y(v), y2: y(v), class: "grid" }));
    const t = s("text", { x: pad.l - 10, y: y(v) + 4, class: "axis", "text-anchor": "end" });
    t.textContent = format(v, step);
    svg.append(t);
  }
  if (baseline !== null && baseline > y0 && baseline < y1) {
    svg.append(
      s("line", { x1: pad.l, x2: W - pad.r, y1: y(baseline), y2: y(baseline), class: "zero" }),
    );
  }
  const ticks = values.length > 2 ? [0, Math.floor((values.length - 1) / 2), values.length - 1] : [0, values.length - 1];
  for (const i of new Set(ticks)) {
    const anchor = i === 0 ? "start" : i === values.length - 1 ? "end" : "middle";
    const t = s("text", { x: x(i), y: H - 8, class: "axis", "text-anchor": anchor });
    t.textContent = day(dates[i]);
    svg.append(t);
  }

  const d = values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const last = values.at(-1);
  const lineTone = baseline === null ? "ink" : tone(last - baseline);
  if (values.length > 1) svg.append(s("path", { d, class: `line line-${lineTone}` }));
  svg.append(s("circle", { cx: x(values.length - 1), cy: y(last), r: 4, class: `dot line-${lineTone}` }));

  const cross = s("line", { y1: pad.t, y2: H - pad.b, class: "cross", visibility: "hidden" });
  const marker = s("circle", { r: 5, class: "marker", visibility: "hidden" });
  const hit = s("rect", {
    x: pad.l,
    y: pad.t,
    width: W - pad.l - pad.r,
    height: H - pad.t - pad.b,
    class: "hit",
  });
  svg.append(cross, marker, hit);

  const show = (evt) => {
    const box = svg.getBoundingClientRect();
    const px = ((evt.clientX - box.left) / box.width) * W;
    const i = Math.max(0, Math.min(values.length - 1, Math.round(((px - pad.l) / (W - pad.l - pad.r)) * (values.length - 1))));
    cross.setAttribute("x1", x(i));
    cross.setAttribute("x2", x(i));
    marker.setAttribute("cx", x(i));
    marker.setAttribute("cy", y(values[i]));
    cross.setAttribute("visibility", "visible");
    marker.setAttribute("visibility", "visible");
    tip.replaceChildren(h("span", { class: "tip-date" }, day(dates[i])), h("strong", {}, format(values[i])));
    tip.hidden = false;
    const left = Math.min(window.innerWidth - tip.offsetWidth - 8, evt.clientX + 14);
    tip.style.left = `${Math.max(8, left)}px`;
    tip.style.top = `${evt.clientY + window.scrollY - tip.offsetHeight - 12}px`;
  };
  const hide = () => {
    cross.setAttribute("visibility", "hidden");
    marker.setAttribute("visibility", "hidden");
    tip.hidden = true;
  };
  hit.addEventListener("pointermove", show);
  hit.addEventListener("pointerleave", hide);

  const rows = dates.map((dt, i) => h("tr", {}, h("td", {}, day(dt)), h("td", { class: "n" }, format(values[i]))));
  const table = h(
    "details",
    { class: "chart-table" },
    h("summary", {}, "Show the numbers"),
    h(
      "div",
      { class: "scroll" },
      h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Date"), h("th", { class: "n" }, label))), h("tbody", {}, rows)),
    ),
  );
  return h("figure", { class: "chart-wrap" }, svg, table);
}

// Categorical colours for the roster graph, in a fixed order that stays distinguishable for
// colour-blind readers next to each other (the dataviz reference palette). A strategy keeps its
// colour by the order it joined, never by its rank.
const SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];

// Several return series on one axis, with a legend, a crosshair that lists every value at a date,
// and a table view.
function multiChart({ series, label }) {
  const dates = [...new Set(series.flatMap((x) => x.dates))].sort();
  const at = series.map((x) => new Map(x.dates.map((d, i) => [d, x.values[i]])));
  const all = series.flatMap((x) => x.values);
  const W = Math.round(Math.min(960, Math.max(320, main.clientWidth || 960)));
  const H = W < 500 ? 220 : 280;
  const pad = { t: 16, r: 16, b: 28, l: 56 };
  const lo = Math.min(...all, 0);
  const hi = Math.max(...all, 0);
  const span = hi - lo || 0.01;
  const step = niceStep(span, 4);
  const y0 = Math.floor((lo - span * 0.04) / step) * step;
  const y1 = Math.ceil((hi + span * 0.04) / step) * step;
  const fmtAxis = (v) => pct(v, stepDigits(step));
  const x = (i) => pad.l + (i / Math.max(dates.length - 1, 1)) * (W - pad.l - pad.r);
  const y = (v) => pad.t + (1 - (v - y0) / (y1 - y0)) * (H - pad.t - pad.b);

  const svg = s("svg", {
    viewBox: `0 0 ${W} ${H}`,
    class: "chart",
    role: "img",
    "aria-label": `${label}, ${day(dates[0])} to ${day(dates.at(-1))}. ${series
      .map((x) => `${x.name} ${pct(x.values.at(-1))}`)
      .join(", ")}`,
  });
  for (let k = 0; y0 + k * step <= y1 + step / 2; k++) {
    const v = y0 + k * step;
    svg.append(s("line", { x1: pad.l, x2: W - pad.r, y1: y(v), y2: y(v), class: "grid" }));
    const t = s("text", { x: pad.l - 10, y: y(v) + 4, class: "axis", "text-anchor": "end" });
    t.textContent = fmtAxis(v);
    svg.append(t);
  }
  svg.append(s("line", { x1: pad.l, x2: W - pad.r, y1: y(0), y2: y(0), class: "zero" }));
  const ticks = dates.length > 2 ? [0, Math.floor((dates.length - 1) / 2), dates.length - 1] : [0, dates.length - 1];
  for (const i of new Set(ticks)) {
    const anchor = i === 0 ? "start" : i === dates.length - 1 ? "end" : "middle";
    const t = s("text", { x: x(i), y: H - 8, class: "axis", "text-anchor": anchor });
    t.textContent = day(dates[i]);
    svg.append(t);
  }

  // A strategy's backtest part is dashed and its live part solid; liveFrom is its first live day.
  const isBacktest = (ser, d) => !ser.liveFrom || d < ser.liveFrom;
  const firstLive = series.map((x) => x.liveFrom).filter((d) => d && d > dates[0] && d <= dates.at(-1)).sort()[0];
  if (firstLive) {
    const i = dates.findIndex((d) => d >= firstLive);
    svg.append(s("line", { x1: x(i), x2: x(i), y1: pad.t, y2: H - pad.b, class: "live-mark" }));
    const t = s("text", { x: x(i) + 6, y: pad.t + 12, class: "axis live-label" });
    t.textContent = "Live";
    svg.append(t);
  }
  const pathOf = (pts) => pts.map(([i, v], j) => `${j ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const paths = series.map((ser, k) => {
    const pts = dates.map((d, i) => [i, at[k].get(d), d]).filter(([, v]) => v !== undefined);
    const back = pts.filter(([, , d]) => isBacktest(ser, d));
    const live = pts.filter(([, , d]) => !isBacktest(ser, d));
    const g = s("g", { class: "series" });
    g.style.setProperty("--c", ser.color);
    if (back.length > 1 || (back.length && live.length)) g.append(s("path", { d: pathOf(back), class: "mline mline-back" }));
    if (live.length) g.append(s("path", { d: pathOf(back.length ? [back.at(-1), ...live] : live), class: "mline" }));
    const [li, lv] = pts.at(-1);
    g.append(s("circle", { cx: x(li), cy: y(lv), r: 4, class: "mdot" }));
    svg.append(g);
    return g;
  });

  const cross = s("line", { y1: pad.t, y2: H - pad.b, class: "cross", visibility: "hidden" });
  const hit = s("rect", { x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, class: "hit" });
  svg.append(cross, hit);
  hit.addEventListener("pointermove", (evt) => {
    const box = svg.getBoundingClientRect();
    const px = ((evt.clientX - box.left) / box.width) * W;
    const i = Math.max(0, Math.min(dates.length - 1, Math.round(((px - pad.l) / (W - pad.l - pad.r)) * (dates.length - 1))));
    cross.setAttribute("x1", x(i));
    cross.setAttribute("x2", x(i));
    cross.setAttribute("visibility", "visible");
    const rows = series
      .map((ser, k) => [ser, at[k].get(dates[i])])
      .filter(([, v]) => v !== undefined)
      .sort((a, b) => b[1] - a[1]);
    const anyBack = rows.some(([ser]) => isBacktest(ser, dates[i]));
    tip.replaceChildren(
      h("span", { class: "tip-date" }, `${day(dates[i])}${anyBack ? ", backtest" : ""}`),
      ...rows.map(([ser, v]) =>
        h("span", { class: "tip-row" }, h("i", { class: "key-line", style: `--c:${ser.color}` }), h("span", {}, ser.name), h("strong", {}, pct(v))),
      ),
    );
    tip.hidden = false;
    const left = Math.min(window.innerWidth - tip.offsetWidth - 8, evt.clientX + 14);
    tip.style.left = `${Math.max(8, left)}px`;
    tip.style.top = `${evt.clientY + window.scrollY - tip.offsetHeight - 12}px`;
  });
  hit.addEventListener("pointerleave", () => {
    cross.setAttribute("visibility", "hidden");
    tip.hidden = true;
  });

  // Legend: hovering or focusing a name brings its line forward.
  const focusOn = (k) => {
    paths.forEach((g, j) => g.classList.toggle("dim", k !== null && j !== k));
    if (k !== null) svg.append(paths[k]), svg.append(cross, hit);
  };
  const legend =
    series.length > 1
      ? h(
          "ul",
          { class: "legend" },
          series.map((ser, k) =>
            h(
              "li",
              {},
              h(
                "a",
                {
                  href: ser.href,
                  onmouseenter: () => focusOn(k),
                  onmouseleave: () => focusOn(null),
                  onfocus: () => focusOn(k),
                  onblur: () => focusOn(null),
                },
                h("i", { class: "key-line", style: `--c:${ser.color}` }),
                ser.name,
              ),
              h("span", { class: "legend-n" }, pct(ser.values.at(-1), 2)),
            ),
          ),
        )
      : null;

  const head = h("tr", {}, h("th", {}, "Date"), series.map((ser) => h("th", { class: "n" }, ser.name)));
  const body = dates.map((d, i) =>
    h(
      "tr",
      {},
      h("td", {}, day(d), series.some((ser) => ser.liveFrom) && series.every((ser) => isBacktest(ser, d)) ? " (backtest)" : ""),
      series.map((_, k) => h("td", { class: "n" }, at[k].has(d) ? pct(at[k].get(d), 2) : "—")),
    ),
  );
  const table = h(
    "details",
    { class: "chart-table" },
    h("summary", {}, "Show the numbers"),
    h("div", { class: "scroll" }, h("table", {}, h("thead", {}, head), h("tbody", {}, body))),
  );
  return h("figure", { class: "chart-wrap" }, svg, legend, table);
}

// The roster as a whole: each day, the strategies' returns weighted by their share of the
// money (cash left out), using today's shares.
function combine(series, weights) {
  const dates = [...new Set(series.flatMap((x) => x.dates))].sort();
  const daily = series.map((x) => {
    const m = new Map();
    x.dates.forEach((d, i) => {
      if (i) m.set(d, (1 + x.values[i]) / (1 + x.values[i - 1]) - 1);
    });
    return m;
  });
  let eq = 1;
  const values = dates.map((d, i) => {
    if (!i) return 0;
    let num = 0;
    let den = 0;
    daily.forEach((m, k) => {
      if (m.has(d)) {
        num += weights[k] * m.get(d);
        den += weights[k];
      }
    });
    if (den) eq *= 1 + num / den;
    return eq - 1;
  });
  return { dates, values };
}

// Whether the roster graph starts with the held-out backtests. On while there is little live
// history; set to false to show only live results by default.
const SHOW_BACKTEST_BY_DEFAULT = true;

// A strategy's backtest curve followed by its live curve, chained so the line continues.
function chain(back, live) {
  if (!back) return live ? { dates: live.dates, values: live.equity.map((v) => v - 1), liveFrom: live.dates[0] } : null;
  const bEnd = back.dates.at(-1);
  const bLast = back.equity.at(-1);
  const dates = [...back.dates];
  const values = back.equity.map((v) => v - 1);
  let liveFrom = null;
  if (live) {
    let base = live.equity[0];
    live.dates.forEach((d, i) => {
      if (d <= bEnd) base = live.equity[i];
      else {
        liveFrom = liveFrom || d;
        dates.push(d);
        values.push((bLast * live.equity[i]) / base - 1);
      }
    });
  }
  return { dates, values, liveFrom: liveFrom || "9999" };
}

function rosterGraph(live) {
  const section = h(
    "section",
    { class: "roster-graph", "aria-labelledby": "graph-h" },
    h("div", { class: "graph-head" }, h("h2", { id: "graph-h" }, "Performance")),
    h("p", { class: "note" }, "Loading the graph."),
  );
  if (!live.length) {
    section.lastChild.textContent = "The graph appears once a strategy is on the roster.";
    return section;
  }
  // Colours follow the order strategies joined, so a strategy keeps its colour as ranks change.
  const ordered = [...live].sort((a, b) => (a.start || "").localeCompare(b.start || "") || a.name.localeCompare(b.name));
  Promise.all(ordered.map((r) => Promise.all([curve(r, "live"), curve(r, "backtest")]))).then((pairs) => {
    const usable = (c) => (c && c.dates.length > 1 ? c : null);
    const build = (withBacktest) =>
      ordered
        .map((r, k) => {
          const [liveC, backC] = pairs[k];
          const c = withBacktest ? chain(usable(backC), usable(liveC)) : chain(null, usable(liveC));
          if (!c || c.dates.length < 2) return null;
          return {
            ...c,
            name: words(r.name),
            href: `#/s/${encodeURIComponent(r.name)}`,
            color: SERIES[k % SERIES.length],
            weight: r.weight || 0,
          };
        })
        .filter(Boolean);

    let view = "individual";
    let withBacktest = SHOW_BACKTEST_BY_DEFAULT;
    const noteEl = h("p", { class: "note" });
    const holder = h("div");
    const draw = () => {
      const series = build(withBacktest);
      const liveCount = build(false).length;
      const missing = ordered.length - liveCount;
      const lead = view === "individual" ? "One line per strategy." : "All strategies together, weighted by their money.";
      const source = withBacktest
        ? liveCount
          ? ["Dashed is the ", term("backtest", "backtest"), ", solid is ", term("live", "live"), "."]
          : ["No live days yet, so this is the ", term("backtest", "backtest"), "."]
        : [];
      const extra = !withBacktest && liveCount && missing ? ` ${missing} joined too recently to show.` : "";
      noteEl.replaceChildren(`${lead} `, ...source, extra);

      if (!series.length) {
        noteEl.replaceChildren();
        holder.replaceChildren(
          h(
            "div",
            { class: "graph-empty" },
            h("p", {}, "No live results yet"),
            h("p", { class: "note" }, "They start after the first trading day. Pick With backtest to see past results."),
          ),
        );
      } else if (view === "individual") {
        holder.replaceChildren(multiChart({ series, label: "Return by strategy" }));
      } else {
        const total = series.reduce((t, x) => t + x.weight, 0);
        const weights = series.map((x) => (total ? x.weight / total : 1 / series.length));
        const c = combine(series, weights);
        const liveFrom = series.map((x) => x.liveFrom).sort()[0];
        holder.replaceChildren(
          multiChart({ series: [{ ...c, liveFrom, name: "All strategies", color: "#233db8" }], label: "Combined return" }),
        );
      }
      for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.view === view));
      for (const b of backBtns) b.setAttribute("aria-pressed", String(b.dataset.on === String(withBacktest)));
    };
    const buttons = [
      ["individual", "Individual"],
      ["combined", "Combined"],
    ].map(([v, text]) =>
      h("button", { type: "button", class: "seg-btn", "data-view": v, onclick: () => { view = v; draw(); } }, text),
    );
    const backBtns = [
      [false, "Live only"],
      [true, "With backtest"],
    ].map(([on, text]) =>
      h("button", { type: "button", class: "seg-btn", "data-on": String(on), onclick: () => { withBacktest = on; draw(); } }, text),
    );
    section.firstChild.append(
      h(
        "div",
        { class: "graph-controls" },
        h("div", { class: "seg-group", role: "group", "aria-label": "Results shown" }, backBtns),
        h("div", { class: "seg-group", role: "group", "aria-label": "Graph view" }, buttons),
      ),
    );
    section.lastChild.replaceWith(noteEl, holder);
    draw();
  });
  return section;
}

// ---------- pages ----------

function emptyState() {
  return h(
    "section",
    { class: "empty" },
    h("h1", {}, "No results yet"),
    h(
      "p",
      {},
      "Results show up after the next daily run, weekdays at 4:30 PM New York time.",
    ),
  );
}

function roster() {
  const cap = data.roster_cap || 8;
  const live = data.strategies
    .filter(isOnRoster)
    .sort(SORTS.gain);
  const bench = data.strategies.filter((r) => r.status === "bench");
  const retired = data.strategies
    .filter((r) => r.status === "retired")
    .sort((a, b) => (b.end || "").localeCompare(a.end || ""))
    .slice(0, 6);
  const tried = data.strategies.length;

  const account = data.account || [];
  // The broker's latest value when the account is loaded, else the last daily run's.
  const equity = acct?.equity ?? account.at(-1)?.equity;
  const since = account.length && equity !== undefined && (acct || account.length > 1) ? equity / account[0].equity - 1 : null;
  const sleeveTotal = live.reduce((t, r) => t + (r.sleeve_usd || 0), 0);
  const total = sleeveTotal + (data.reserve_usd || 0);

  const head = h(
    "section",
    { class: "lede" },
    h(
      "div",
      { class: "lede-text" },
      h("h1", {}, "The roster"),
      h(
        "p",
        {},
        "The ", term("strategy", "strategies"), ` trading right now, best first. ${tried} ideas tried so far.`,
      ),
    ),
    h(
      "p",
      { class: "spots", "aria-label": `${live.length} of ${cap} spots filled` },
      h("span", { class: "spots-n" }, String(live.length)),
      h("span", { class: "spots-of" }, `of ${cap} spots filled`),
    ),
  );

  // The account, split into each strategy's sleeve plus the cash reserve.
  const strip = h("ol", { class: "strip", "aria-label": "How the account is split" });
  for (const r of live) {
    const share = total ? (r.sleeve_usd || 0) / total : 0;
    strip.append(
      h(
        "li",
        {
          class: `seg seg-${tone(realGain(r))}${r.status === "probation" ? " seg-probation" : ""}${share < 0.07 ? " seg-narrow" : ""}`,
          style: `flex-grow:${share}`,
        },
        h(
          "a",
          {
            href: `#/s/${encodeURIComponent(r.name)}`,
            "aria-label": `${words(r.name)}: ${usd(r.sleeve_usd)}, ${pct(realGain(r), 2)}`,
          },
          h("span", { class: "seg-name" }, words(r.name)),
          h("span", { class: "seg-figs" }, `${usd(r.sleeve_usd)}`),
        ),
      ),
    );
  }
  if (data.reserve_usd > 0.5) {
    const share = total ? data.reserve_usd / total : 1;
    strip.append(
      h(
        "li",
        { class: "seg seg-reserve", style: `flex-grow:${share}` },
        h("span", {}, h("span", { class: "seg-name" }, "Cash reserve"), h("span", { class: "seg-figs" }, usd(data.reserve_usd))),
      ),
    );
  }
  const accountBlock = h(
    "section",
    { class: "account", "aria-labelledby": "account-h" },
    h(
      "div",
      { class: "account-head" },
      h("h2", { id: "account-h" }, "Where the money sits"),
      h(
        "p",
        { class: "account-total" },
        equity !== undefined ? usd(equity) : usd(total),
        since !== null ? h("span", { class: `t-${tone(since)}` }, ` ${pct(since)} since the first live run`) : null,
      ),
    ),
    strip,
    h(
      "p",
      { class: "key" },
      h("span", { class: "sw sw-up" }), "Up ",
      h("span", { class: "sw sw-down" }), "Down ",
      h("span", { class: "sw sw-flat" }), "Flat ",
      h("span", { class: "sw sw-reserve" }), "Cash. ",
      "Each starts with an equal share. Winners get more, up to 40%.",
    ),
  );

  // Standings, sortable by any number column; best gain first, Sharpe breaks ties.
  const body = h("tbody");
  const fillBody = () => {
    const rows = [...live].sort(SORTS[rosterSort.key]);
    if (rosterSort.dir > 0) rows.reverse();
    body.replaceChildren(
      ...rows.map((r, i) =>
        h(
          "tr",
          { class: "row-link", onclick: (e) => { if (!e.target.closest("a, button, .term")) location.hash = `#/s/${encodeURIComponent(r.name)}`; } },
          h("td", { class: "pos" }, String(i + 1)),
          h(
            "th",
            { scope: "row" },
            strategyLink(r),
            h("span", { class: "sub" }, family(r.family), r.status === "probation" ? `, on probation until ${day(r.probation_until)}` : ""),
            stocksLine(r),
          ),
          h("td", { class: `n gain t-${tone(realGain(r))}` }, pct(realGain(r), 2)),
          h("td", { class: "n" }, num(r.sharpe_today)),
          stocksCell(r),
          h("td", { class: "n wide" }, usd(inStocks(r))),
          h("td", { class: "n wide" }, usd(cashLeft(r))),
          h("td", { class: `n wide t-${tone(profit(r))}` }, signedUsd(profit(r), profit(r) !== null && Math.abs(profit(r)) < 100 ? 2 : 0)),
          h("td", { class: "wide" }, day(r.start)),
        ),
      ),
    );
    for (let i = live.length; i < cap; i++) {
      body.append(
        h(
          "tr",
          { class: "open" },
          h("td", { class: "pos" }, String(i + 1)),
          h("td", { colspan: 8 }, i === live.length ? "Open spot. Filled when a new strategy passes its checks." : "Open spot"),
        ),
      );
    }
    for (const th of headCells) {
      const on = th.dataset.key === rosterSort.key;
      th.setAttribute("aria-sort", on ? (rosterSort.dir < 0 ? "descending" : "ascending") : "none");
      // Both arrows when idle; the active one alone when sorted.
      const icon = th.querySelector(".sort");
      const up = s("path", { d: "M5 1 9 5H1Z" });
      const down = s("path", { d: "M5 11 1 7h8Z" });
      icon.replaceChildren(...(on ? [rosterSort.dir < 0 ? down : up] : [up, down]));
      icon.classList.toggle("on", on);
    }
  };
  const sortable = (key, label, cls) =>
    h(
      "th",
      { class: cls, scope: "col", "data-key": key },
      label,
      h(
        "button",
        {
          type: "button",
          class: "sort-btn",
          "aria-label": `Sort by ${typeof label === "string" ? label : label.textContent}`,
          onclick: () => {
            rosterSort = rosterSort.key === key ? { key, dir: -rosterSort.dir } : { key, dir: -1 };
            fillBody();
          },
        },
        s("svg", { class: "sort", viewBox: "0 0 10 12", width: "10", height: "12", "aria-hidden": "true" }),
      ),
    );
  const headCells = [
    sortable("gain", term("gain"), "n"),
    sortable("sharpe", term("sharpe"), "n"),
    sortable("stocks", "Stocks", "n wide"),
    sortable("money", "In stocks", "n wide"),
    sortable("cash", "Cash", "n wide"),
    sortable("profit", "Profit", "n wide"),
    sortable("joined", "Joined", "wide"),
  ];
  fillBody();
  refreshStandings = () => body.isConnected && fillBody();
  const standings = h(
    "section",
    { class: "standings", "aria-labelledby": "standings-h" },
    h("h2", { id: "standings-h" }, "Standings"),
    h(
      "p",
      { class: "note" },
      "Pick a strategy to see the stocks it owns. Gain is on the money each strategy was given. Cash is the part it hasn't spent yet.",
    ),
    h(
      "div",
      { class: "scroll" },
      h(
        "table",
        { class: "table" },
        h(
          "thead",
          {},
          h(
            "tr",
            {},
            h("th", { class: "pos", scope: "col" }, h("span", { class: "sr" }, "Position")),
            h("th", { scope: "col" }, "Strategy"),
            headCells,
          ),
        ),
        body,
      ),
    ),
  );

  const parts = [head, standings, rosterGraph(live), accountBlock];

  if (bench.length) {
    parts.push(
      h(
        "section",
        { class: "aside-list" },
        h("h2", {}, term("bench", "On the bench")),
        h("p", {}, "Waiting for a spot to open."),
        h(
          "ul",
          {},
          bench.map((r) =>
            h("li", {}, strategyLink(r), h("span", { class: "sub" }, `Sharpe ${num(r.sharpe_today)}, benched ${day(r.end)}`)),
          ),
        ),
      ),
    );
  }

  const chartSection = h(
    "section",
    { class: "equity", "aria-labelledby": "equity-h" },
    h("h2", { id: "equity-h" }, "Account value"),
  );
  if (account.length > 1) {
    chartSection.append(
      lineChart({
        dates: account.map((a) => a.date),
        values: account.map((a) => a.equity),
        format: (v) => usd(v),
        label: "Account value",
        baseline: account[0].equity,
      }),
    );
  } else {
    chartSection.append(h("p", { class: "note" }, "Starts after two days of data."));
  }
  parts.push(chartSection);

  if (retired.length) {
    parts.push(
      h(
        "section",
        { class: "aside-list" },
        h("h2", {}, term("retired", "Recently retired")),
        h(
          "ul",
          {},
          retired.map((r) => h("li", {}, strategyLink(r), h("span", { class: "sub" }, `${day(r.end)}. ${reasonText(r)}`))),
        ),
      ),
    );
  }
  return parts;
}

function readQuery() {
  const q = new URLSearchParams(location.hash.split("?")[1] || "");
  return { status: q.get("status") || "all", family: q.get("family") || "all", q: q.get("q") || "", sort: q.get("sort") || "tested" };
}

function writeQuery(state) {
  const q = new URLSearchParams();
  if (state.status !== "all") q.set("status", state.status);
  if (state.family !== "all") q.set("family", state.family);
  if (state.q) q.set("q", state.q);
  if (state.sort !== "tested") q.set("sort", state.sort);
  const qs = q.toString();
  history.replaceState(null, "", `#/strategies${qs ? `?${qs}` : ""}`);
}

function strategies() {
  const state = readQuery();
  const all = data.strategies;
  const counts = {};
  for (const r of all) counts[r.status] = (counts[r.status] || 0) + 1;
  const families = [...new Set(all.map((r) => r.family || "other"))].sort((a, b) => family(a).localeCompare(family(b)));

  const tbody = h("tbody");
  const count = h("p", { class: "count", "aria-live": "polite" });
  const sorters = {
    tested: (a, b) => (b.tested || "").localeCompare(a.tested || "") || a.name.localeCompare(b.name),
    gain: (a, b) => (b.gain_pct ?? -9) - (a.gain_pct ?? -9),
    name: (a, b) => a.name.localeCompare(b.name),
  };

  const render = () => {
    writeQuery(state);
    const needle = state.q.trim().toLowerCase();
    const rows = all
      .filter((r) => state.status === "all" || r.status === state.status)
      .filter((r) => state.family === "all" || (r.family || "other") === state.family)
      .filter((r) => !needle || words(r.name).includes(needle) || (r.description || "").toLowerCase().includes(needle))
      .sort(sorters[state.sort] || sorters.tested);
    count.textContent = `${rows.length} of ${all.length} strategies`;
    if (!rows.length) {
      tbody.replaceChildren(
        h(
          "tr",
          {},
          h(
            "td",
            { colspan: 6, class: "none" },
            "Nothing matches. ",
            h("button", { class: "link", type: "button", onclick: () => { Object.assign(state, { status: "all", family: "all", q: "" }); syncControls(); render(); } }, "Clear filters"),
          ),
        ),
      );
      return;
    }
    tbody.replaceChildren(
      ...rows.map((r) =>
        h(
          "tr",
          {},
          h(
            "th",
            { scope: "row" },
            strategyLink(r),
            h("span", { class: "sub" }, family(r.family)),
            isOnRoster(r) ? null : h("span", { class: "sub why-inline" }, reasonText(r)),
          ),
          h("td", {}, statusTag(r)),
          h(
            "td",
            { class: "n" },
            h("span", { class: `gain t-${tone(r.gain_pct)}` }, pct(r.gain_pct)),
            r.gain_source ? h("span", { class: "sub" }, r.gain_source === "live" ? "live" : "backtest") : null,
          ),
          h("td", { class: "n wide" }, num(r.backtest_sharpe)),
          h("td", { class: "wide" }, day(r.tested)),
          h("td", { class: "why wide" }, isOnRoster(r) ? "" : reasonText(r)),
        ),
      ),
    );
  };

  const statusButtons = ["all", "live", "probation", "bench", "retired", "rejected"]
    .filter((st) => st === "all" || counts[st])
    .map((st) =>
      h(
        "button",
        {
          type: "button",
          class: "seg-btn",
          "data-status": st,
          "aria-pressed": String(state.status === st),
          onclick: () => {
            state.status = st;
            syncControls();
            render();
          },
        },
        st === "all" ? "All" : statusLabel(st),
        h("span", { class: "c" }, String(st === "all" ? all.length : counts[st])),
      ),
    );
  const famSelect = h(
    "select",
    { id: "fam", onchange: (e) => { state.family = e.target.value; render(); } },
    h("option", { value: "all" }, "All kinds"),
    families.map((f) => h("option", { value: f }, family(f))),
  );
  const search = h("input", {
    id: "q",
    type: "search",
    placeholder: "Name or idea",
    value: state.q,
    oninput: (e) => { state.q = e.target.value; render(); },
  });
  const sortSelect = h(
    "select",
    { id: "sort", onchange: (e) => { state.sort = e.target.value; render(); } },
    h("option", { value: "tested" }, "Newest first"),
    h("option", { value: "gain" }, "Highest gain first"),
    h("option", { value: "name" }, "A to Z"),
  );
  function syncControls() {
    for (const b of statusButtons) b.setAttribute("aria-pressed", String(b.dataset.status === state.status));
    famSelect.value = state.family;
    search.value = state.q;
    sortSelect.value = state.sort;
  }
  syncControls();
  render();

  return [
    h(
      "section",
      { class: "lede lede-plain" },
      h(
        "div",
        { class: "lede-text" },
        h("h1", {}, "Every strategy tried"),
        h(
          "p",
          {},
          "Every idea the agents came up with, and what happened to it.",
        ),
      ),
    ),
    h(
      "div",
      { class: "controls" },
      h("div", { class: "seg-group", role: "group", "aria-label": "Status" }, statusButtons),
      h(
        "div",
        { class: "fields" },
        h("label", { class: "field" }, h("span", {}, "Kind of idea"), famSelect),
        h("label", { class: "field" }, h("span", {}, "Search"), search),
        h("label", { class: "field" }, h("span", {}, "Sort"), sortSelect),
      ),
    ),
    count,
    h(
      "div",
      { class: "scroll" },
      h(
        "table",
        { class: "table all" },
        h(
          "thead",
          {},
          h(
            "tr",
            {},
            h("th", { scope: "col" }, "Strategy"),
            h("th", { scope: "col" }, "Status"),
            h("th", { class: "n", scope: "col" }, term("gain")),
            h("th", { class: "n wide", scope: "col" }, term("sharpe", "Test Sharpe")),
            h("th", { class: "wide", scope: "col" }, "Tested"),
            h("th", { class: "wide", scope: "col" }, "Why"),
          ),
        ),
        tbody,
      ),
    ),
  ];
}

function detail(name) {
  const row = data.strategies.find((r) => r.name === name);
  if (!row) {
    return [
      h(
        "section",
        { class: "empty" },
        h("h1", {}, "Strategy not found"),
        h("p", {}, "No strategy has that name. ", h("a", { href: "#/strategies" }, "See every strategy tried")),
      ),
    ];
  }
  const facts = [
    ["Status", statusTag(row)],
    [term("family", "Kind of idea"), family(row.family)],
    ["Tested", day(row.tested)],
  ];
  if (isOnRoster(row) || row.status === "bench" || (row.status === "retired" && row.start !== row.tested)) {
    facts.push(["Joined", day(row.start)]);
  }
  if (row.status === "probation") facts.push(["Probation ends", day(row.probation_until)]);
  if (row.end && row.status !== "rejected") facts.push([row.status === "bench" ? "Benched" : "Left", day(row.end)]);
  facts.push([term("sharpe", "Test Sharpe"), num(row.backtest_sharpe)]);
  facts.push([term("backtest", "Test gain"), pct(row.backtest_gain_pct)]);
  if (row.sharpe_today !== undefined && row.sharpe_today !== null) facts.push([term("sharpe", "Sharpe today"), num(row.sharpe_today)]);
  if (row.sleeve_usd) {
    facts.push(["Money", usd(row.sleeve_usd)]);
    facts.push(["Share of account", pct(row.weight, 0).replace("+", "")]);
  }

  const charts = h("div", { class: "charts" });
  const chartFor = (c, title, note) =>
    h(
      "section",
      { class: "chart-block" },
      h("h2", {}, title),
      h("p", { class: "note" }, note),
      lineChart({
        dates: c.dates,
        values: c.equity.map((v) => v - 1),
        format: (v, step) => pct(v, step === undefined ? 1 : stepDigits(step)),
        label: "Return",
        baseline: 0,
      }),
    );
  Promise.all([curve(row, "live"), curve(row, "backtest")]).then(([live, back]) => {
    if (live) charts.append(chartFor(live, "Live", "Its stocks in the practice account since it joined, as a share of the money it was given."));
    else if (isOnRoster(row)) {
      charts.append(
        h("section", { class: "chart-block" }, h("h2", {}, "Live"), h("p", { class: "note" }, "Starts after its first trading day.")),
      );
    }
    if (back) charts.append(chartFor(back, "Backtest", "How it did on the last 6 months of past prices, which it never saw while being built."));
    if (!live && !back) charts.append(h("p", { class: "note" }, "No graph for this one."));
  });

  const thesis = (row.description || "").split("\n").filter(Boolean);
  const verdict =
    row.status === "rejected" || row.status === "retired"
      ? h(
          "section",
          { class: "verdict" },
          h("h2", {}, row.status === "rejected" ? "Why it was rejected" : "Why it was retired"),
          h("p", { class: "verdict-main" }, reasonText(row) || "No reason recorded."),
          row.notes && row.stage === "review"
            ? h("blockquote", {}, h("p", {}, annotate(row.notes)), h("footer", {}, "Code review agent"))
            : null,
          row.notes && (row.stage === "sandbox" || row.stage === "static")
            ? h("pre", { class: "error" }, h("code", {}, row.notes))
            : null,
        )
      : null;

  const statusHistory = (row.status_history || []).length
    ? h(
        "section",
        { class: "timeline" },
        h("h2", {}, "Status history"),
        h(
          "ol",
          {},
          row.status_history.map((e) => h("li", {}, h("time", { datetime: e.date }, day(e.date)), " ", statusLabel(e.status))),
        ),
      )
    : null;

  return [
    h("p", { class: "crumb" }, h("a", { href: "#/strategies" }, "Every strategy tried")),
    h(
      "section",
      { class: "detail-head" },
      h("div", {}, h("h1", {}, words(row.name)), h("p", { class: "code-name" }, h("code", {}, row.name))),
      h(
        "p",
        { class: "big-gain" },
        bigGain(row),
      ),
    ),
    h(
      "div",
      { class: "detail-body" },
      h(
        "div",
        { class: "detail-main" },
        isOnRoster(row) ? liveBlock(() => positionsBlock(row)) : null,
        thesis.length ? h("section", { class: "thesis" }, h("h2", {}, "The idea"), thesis.map((p) => h("p", {}, annotate(p)))) : null,
        charts,
        verdict,
      ),
      h(
        "aside",
        { class: "detail-side" },
        h("dl", { class: "facts" }, facts.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])),
        statusHistory,
      ),
    ),
  ];
}

// ---------- routing ----------

function route() {
  tip.hidden = true;
  const hash = location.hash.replace(/^#/, "") || "/";
  const path = hash.split("?")[0];
  let page = "roster";
  let content;
  if (!data) content = [emptyState()];
  else if (path.startsWith("/s/")) {
    page = "strategies";
    content = detail(decodeURIComponent(path.slice(3)));
  } else if (path === "/strategies") {
    page = "strategies";
    content = strategies();
  } else content = roster();
  for (const a of document.querySelectorAll("[data-nav]")) {
    if (a.dataset.nav === page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  main.replaceChildren(...content);
  const h1 = main.querySelector("h1");
  document.title = h1 && path !== "/" ? `${h1.textContent} | Agent Trading Desk` : "Agent Trading Desk";
}

async function start() {
  try {
    try {
      data = await getJSON(`${LIVE_DATA}strategies.json${fresh()}`);
      dataBase = LIVE_DATA;
    } catch {
      data = await getJSON(`${LOCAL_DATA}strategies.json`);
    }
    if (!data.strategies || !data.strategies.length) data = null;
  } catch {
    data = null;
  }
  await loadAccount();
  document.querySelector(".foot").append(glossary());
  if (data?.updated) {
    const t = new Date(data.updated);
    document.getElementById("updated").textContent = `Last updated ${t.toLocaleString("en-US", {
      dateStyle: "medium",
      timeStyle: "short",
    })}.`;
  }
  let lastPath = null;
  const onHash = () => {
    const path = (location.hash.split("?")[0] || "#/");
    route();
    if (path !== lastPath && lastPath !== null) {
      window.scrollTo(0, 0);
      main.focus({ preventScroll: true });
    }
    lastPath = path;
  };
  window.addEventListener("hashchange", onHash);
  onHash();
}

// The account's real positions: live from the Worker if it's set up and answering, else the
// last daily run's copy.
async function loadAccount() {
  if (!data) return;
  const q = dataBase === LIVE_DATA ? fresh() : "";
  const daily = (file) => getJSON(`${dataBase}${file}${q}`).catch(() => null);
  const [saved, owners, live] = await Promise.all([
    daily("account.json"),
    daily("owners.json"),
    daily("../live.json"),
  ]);
  acct = saved;
  stockOwners = owners;
  if (!live?.url?.startsWith("https://")) return;
  liveAccountUrl = `${live.url}/account`;
  try {
    acct = await getJSON(liveAccountUrl);
  } catch {
    // keep the daily copy
  }
}

// While the page is open and visible, ask for live prices every 30 seconds.
function pollLive() {
  if (!liveAccountUrl || !data) return;
  setInterval(async () => {
    if (document.hidden) return;
    try {
      const next = await getJSON(liveAccountUrl);
      acct = next;
      refreshLiveBlocks();
      refreshTotal();
    } catch {
      // keep showing the last prices
    }
  }, LIVE_EVERY_MS);
}

// The account value at the top of the roster page.
function refreshTotal() {
  const el = main.querySelector(".account-total");
  if (!el || !acct) return;
  const first = data.account?.[0]?.equity;
  el.replaceChildren(
    usd(acct.equity),
    first ? h("span", { class: `t-${tone(acct.equity / first - 1)}` }, ` ${pct(acct.equity / first - 1)} since the first live run`) : null,
  );
}

start().then(pollLive);
