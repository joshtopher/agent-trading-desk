// What every page of the dashboard shares: plain meanings of trading words, formatting,
// small DOM helpers and the charts. Knows nothing about any one desk.

const main = document.getElementById("main");
export const tip = document.getElementById("tip");

export const STATUS = {
  live: { label: "On the roster", order: 0 },
  probation: { label: "Probation", order: 1 },
  bench: { label: "Bench", order: 2 },
  retired: { label: "Retired", order: 3 },
  rejected: { label: "Rejected", order: 4 },
};

export const FAMILY = {
  dip_buying: "Dip buying",
  trend_following: "Trend following",
  time_series_momentum: "Momentum",
  breakout: "Breakout",
  calendar: "Calendar",
  volatility: "Volatility",
  volume: "Volume",
  market_regime: "Market regime",
  sell_premium: "Selling options",
  buy_volatility: "Betting on a big move",
  swing_trend: "Trend over days",
  swing_reversal: "Bounce over days",
  intraday_momentum: "Same-day momentum",
  intraday_reversal: "Same-day bounce",
  other: "Other",
};

export const REASON = {
  no_edge: "No better than just holding the stocks",
  too_risky: "Dropped too far at its worst",
  too_few_trades: "Too few trades to judge",
  sandbox: "Its code crashed",
  lookahead: "It peeked at future prices",
  contract: "It broke one of the format's rules",
  wrong_structure: "The options didn't match the idea",
  unsafe_code: "Its code did something unsafe",
  loses_in_training: "Lost money on the older months, so it wasn't put to the final test",
  ignored_kind: "It wasn't the kind asked for",
  duplicate: "Same trades as an earlier strategy",
  overused_family: "Too many recent ideas of this kind",
  rejected: "The code reviewer said no",
  bar: "Failed the test",
  review: "The code reviewer said no",
};

// Plain meanings for trading words, for readers who have never traded. Each shows in a small
// popup on hover, tap or keyboard focus, and in the "What the words mean" list at the bottom.
// "match" finds the word inside strategy descriptions the agents wrote.
export const TERMS = {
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
    def: "Replaying a strategy on past prices to see how it would have done. The final check uses the last 6 months. The AI never sees those prices or how ideas scored on them. Until Dec 24, 2026 it did see the scores of rejected ideas, so older strategies may look better than they are.",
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
  sp500: {
    word: "S&P 500",
    def: "The 500 biggest US companies, counted together. When people say 'the market is up', they usually mean this.",
    match: /\bS&P 500\b/,
  },
  nasdaq: {
    word: "Nasdaq 100",
    def: "The 100 biggest companies on the Nasdaq stock exchange, mostly tech like Apple, Microsoft and Nvidia. It moves more than the S&P 500.",
    match: /\bNasdaq( 100)?\b/i,
  },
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
  option: {
    word: "Option",
    def: "A contract for the right to buy or sell 100 shares of a stock at a set price until a set date. It costs much less than the shares, but can end up worth nothing.",
  },
  call: { word: "Call", def: "An option to buy. It gains when the stock rises." },
  put: { word: "Put", def: "An option to sell. It gains when the stock falls." },
  strike: { word: "Strike", def: "The set price in an option.", match: /\bstrikes?\b/i },
  expiry: { word: "Expiry", def: "The last day an option counts.", match: /\bexpir(y|ies|ation)\b/i },
  premium: {
    word: "Premium",
    def: "The price of an option. A buyer pays it; a seller is paid it up front and takes on the risk.",
    match: /\bpremiums?\b/i,
  },
  iv: {
    word: "Implied volatility (IV)",
    def: "How much the options market expects a stock to jump around. When it's high, options cost more.",
    match: /\bimplied vol(atility)?\b|\bIV( rank)?\b/i,
  },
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
export function term(key, text) {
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
export function annotate(text) {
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

export function glossary() {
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
export const COMPANY = {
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

export function shares(x) {
  if (x === null || x === undefined) return "—";
  return x.toLocaleString("en-US", { maximumFractionDigits: Math.abs(x) < 10 ? 3 : 1 });
}

export function signedUsd(x, digits = 0) {
  if (x === null || x === undefined) return "—";
  return `${x > 0.005 ? "+" : ""}${usd(x, digits)}`;
}

// ---------- helpers ----------

export function h(tag, attrs = {}, ...children) {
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
export function s(tag, attrs = {}) {
  const node = document.createElementNS(svgNS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

export const words = (name) => name.replace(/_/g, " ");
export const sentence = (t) => t.charAt(0).toUpperCase() + t.slice(1);
export const family = (f) => FAMILY[f] || (f ? sentence(words(f)) : "Other");
export const statusLabel = (st) => STATUS[st]?.label || st;
export const isOnRoster = (row) => row.status === "live" || row.status === "probation";

export function pct(x, digits = 1) {
  if (x === null || x === undefined) return "—";
  const v = x * 100;
  const half = 0.5 / 10 ** digits; // below this it rounds to zero: no sign
  const sign = v >= half ? "+" : v <= -half ? "−" : "";
  return `${sign}${Math.abs(v).toFixed(digits)}%`;
}

export function usd(x, digits = 0) {
  if (x === null || x === undefined) return "—";
  const sign = x < 0 ? "−" : "";
  return `${sign}$${Math.abs(x).toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

export const num = (x, digits = 2) =>
  x === null || x === undefined ? "—" : x.toFixed(digits).replace(/^-(?=.*[1-9])/, "−").replace(/^-/, "");

export function tone(x) {
  if (x === null || x === undefined || Math.abs(x) < 0.0005) return "flat";
  return x > 0 ? "up" : "down";
}

export function day(iso) {
  if (!iso || !/^\d{4}-\d{2}-\d{2}/.test(iso)) return iso || "—";
  const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, d)).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  });
}

export function reasonText(row) {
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
export function stepDigits(step) {
  const v = step * 100;
  const exact = (x) => Math.abs(x - Math.round(x)) < 1e-9;
  return exact(v) ? 0 : exact(v * 10) ? 1 : 2;
}

// Round axis steps to 1, 2, 2.5 or 5 times a power of ten.
export function niceStep(range, count) {
  const raw = range / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const f = raw / mag;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * mag;
}

export async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return res.json();
}

export function statusTag(row) {
  return h("span", { class: `status status-${row.status}` }, statusLabel(row.status));
}

// ---------- chart ----------

// A single-series line chart with a zero line, a hover crosshair and a table view.

export function lineChart({ dates, values, format, label, baseline = null, maxWidth = 720 }) {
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
export const SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];

// Several return series on one axis, with a legend, a crosshair that lists every value at a date,
// and a table view.
export function multiChart({ series, label, digits = 1, legend: showLegend = true }) {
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
      .map((x) => `${x.name} ${pct(x.values.at(-1), digits)}`)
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
        h("span", { class: "tip-row" }, h("i", { class: "key-line", style: `--c:${ser.color}` }), h("span", {}, ser.name), h("strong", {}, pct(v, digits))),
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
    showLegend && series.length > 1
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
export function combine(series, weights) {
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
