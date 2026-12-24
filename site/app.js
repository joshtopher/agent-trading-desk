// Agent Trading Desk dashboard. Reads data/strategies.json and data/curves/*.json, which the
// live loop writes after each daily run (trading/core/history.py). No build step, no backend.
// The data is read live from the repo's main branch, so a new commit shows up within minutes
// without a deploy; the copy deployed with the site is the fallback.

import {
  annotate,
  COMPANY,
  day,
  family,
  getJSON,
  glossary,
  h,
  isOnRoster,
  lineChart,
  multiChart,
  num,
  pct,
  reasonText,
  s,
  SERIES,
  shares,
  signedUsd,
  statusLabel,
  stepDigits,
  term,
  title,
  tip,
  tone,
  usd,
  words,
} from "./shared.js?v=20261224m";
import { accountOverview, ideaField, OUTCOMES, outcome, readHistory, shortDay } from "./overview.js?v=20261224m";
import { optionsPage, optionsStrategy } from "./options.js?v=20261224m";

const main = document.getElementById("main");
const LIVE_DATA = "https://raw.githubusercontent.com/joshtopher/agent-trading-desk/dashboard-preview/site/data/stocks/";
const LOCAL_DATA = "data/stocks/";
let dataBase = LOCAL_DATA;
// GitHub caches these files for a few minutes; a per-minute query string keeps it short.
const fresh = () => `?t=${Math.floor(Date.now() / 60000)}`;
// The paper account with live prices, from a small Cloudflare Worker that keeps the broker
// keys as its secrets (live-prices/worker.js). The "live prices" workflow puts its address in
// data/live.json. With no address: prices from the last daily run (data/account.json).
let liveAccountUrl = "";
let readPast = null;
const LIVE_EVERY_MS = 30_000;
const HISTORY_EVERY_MS = 300_000;
// Strategies tested up to this day could have been shaped by the final test's scores.
const SCORES_HIDDEN = "2026-12-24";
let tradingView = "money";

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
let refreshOverview = null;
const liveRender = new WeakMap();
function liveBlock(render) {
  const el = render();
  liveRender.set(el, render);
  el.dataset.live = "";
  return el;
}

function refreshLiveBlocks() {
  if (refreshStandings) refreshStandings();
  if (refreshOverview) refreshOverview();
  for (const el of main.querySelectorAll("[data-live]")) {
    const render = liveRender.get(el);
    if (render) el.replaceWith(liveBlock(render));
  }
}

// What a strategy made or lost on stocks it sold: the daily run's figure, plus any sales since
// then, which only the live account knows about.
function soldProfit(row) {
  let total = row.sold_profit_usd || 0;
  for (const sale of acct?.source === "live" ? acct.sales || [] : []) {
    const was = savedAcct?.positions.find((p) => p.symbol === sale.symbol);
    if (!was || new Date(sale.ts) <= new Date(savedAcct.updated)) continue;
    const own = owners(sale.symbol);
    const mine = own.find((o) => o.row === row);
    if (mine) total += ((sale.price - was.avg_entry_price) * sale.qty * mine.w) / own.reduce((t, o) => t + o.w, 0);
  }
  return total;
}

// A roster strategy's real numbers from its share of the account's stocks: what it paid,
// what that's worth now, the gain, and the cash it hasn't spent yet. Null when the account
// isn't loaded.
function realStats(row) {
  const mine = slices(row);
  if (!mine) return null;
  const paid = mine.reduce((t, m) => t + m.paid, 0);
  const value = mine.reduce((t, m) => t + m.value, 0);
  const sold = soldProfit(row);
  const gain = mine.reduce((t, m) => t + m.gain, 0) + sold;
  // The money it was given: its sleeve less what the sleeve has made or lost.
  const budget = (row.sleeve_usd || 0) - (row.sleeve_profit_usd || 0);
  return {
    paid,
    value,
    gain,
    budget,
    gainPct: budget ? gain / budget : null,
    sold,
    cash: Math.max(0, budget + sold - paid),
  };
}

// Gain on the stocks it really bought, sold ones too, when the account is loaded; else its
// own-signal gain.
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
    block.append(h("p", { class: "small" }, "Shows after the next daily run."));
    return block;
  }
  const notYet = wanted.filter((sym) => !mine.some((m) => m.symbol === sym));
  const wantsLine = notYet.length
    ? h(
        "p",
        { class: "small" },
        `Wants to buy at the next trade: ${notYet.map((sym) => COMPANY[sym] || sym).join(", ")}.`,
      )
    : null;
  if (!mine.length) {
    const { sold } = realStats(row);
    if (Math.abs(sold) > 0.005) {
      block.append(h("p", {}, `Stocks it sold ${sold > 0 ? "made" : "lost"} ${usd(Math.abs(sold), 2)}.`));
    }
    block.append(
      h("p", { class: "small" }, notYet.length ? "Nothing yet." : "Nothing right now. It's waiting for its next buy signal."),
      ...(wantsLine ? [wantsLine] : []),
    );
    return block;
  }
  const paid = mine.reduce((t, m) => t + m.paid, 0);
  const value = mine.reduce((t, m) => t + m.value, 0);
  const gain = mine.reduce((t, m) => t + m.gain, 0);
  const { cash, sold } = realStats(row);
  block.append(
    h(
      "p",
      { class: "small" },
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
          mine.length > 1
            ? h(
                "tr",
                { class: "total" },
                h("th", { scope: "row" }, h("span", { class: "stock" }, "Total")),
                moneyCells(null, paid, value, gain, paid ? gain / paid : null),
              )
            : null,
          Math.abs(sold) > 0.005
            ? h(
                "tr",
                {},
                h("th", { scope: "row" }, h("span", { class: "stock" }, "Already sold"), h("span", { class: "sub" }, "Made or lost on past sales")),
                h("td", {}),
                h("td", { class: "n wide" }),
                h("td", { class: "n" }),
                h("td", { class: `n gain t-${tone(sold / (row.sleeve_usd || 1))}` }, signedUsd(sold, Math.abs(sold) < 100 ? 2 : 0)),
              )
            : null,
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
let past = null; // what the account and the market were worth over time (site/overview.js)
let savedAcct = null; // the last daily run's copy, to spot what was sold since
// {plan, owners: {symbol: {strategy: weight}}}: who each stock was bought for.
let stockOwners = null;
const curveCache = new Map();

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

// "Failed the test on past prices", then the reason in plain words.
function whatHappened(row) {
  const why = row.status === "rejected" || row.status === "retired" ? reasonText(row, true) : "";
  return [OUTCOMES[outcome(row)], why ? h("span", { class: "sub" }, why) : null];
}

function strategyLink(row, cls = "name") {
  return h("a", { class: cls, href: `#/s/${encodeURIComponent(row.name)}` }, title(row.name));
}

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

function strategyGraph(live) {
  const holder = h("div", {}, h("p", { class: "small" }, "Loading the graph."));
  // Colours follow the order strategies joined, so a strategy keeps its colour as ranks change.
  const ordered = [...live].sort((a, b) => (a.start || "").localeCompare(b.start || "") || a.name.localeCompare(b.name));
  Promise.all(ordered.map((r) => Promise.all([curve(r, "live"), curve(r, "backtest")]))).then((pairs) => {
    const usable = (c) => (c && c.dates.length > 1 ? c : null);
    const draw = (withBacktest) => {
      const series = ordered
        .map((r, k) => {
          const [liveC, backC] = pairs[k];
          const c = withBacktest ? chain(usable(backC), usable(liveC)) : chain(null, usable(liveC));
          if (!c || c.dates.length < 2) return null;
          return { ...c, name: title(r.name), href: `#/s/${encodeURIComponent(r.name)}`, color: SERIES[k % SERIES.length] };
        })
        .filter(Boolean);
      // Without the past test every line is live from its first day.
      if (!withBacktest) for (const x of series) x.liveFrom = "0000";
      const missing = ordered.length - series.length;
      holder.replaceChildren(
        h(
          "div",
          { class: "row-between" },
          h(
            "p",
            { class: "small" },
            withBacktest
              ? ["Dashed is the ", term("backtest", "test on past prices"), ", solid is ", term("live", "live"), "."]
              : `Since each one joined.${missing ? ` ${missing} joined too recently to show.` : ""}`,
          ),
          switcher("Results shown", [["live", "Live only"], ["test", "With past test"]], withBacktest ? "test" : "live", (v) => draw(v === "test")),
        ),
        series.length ? multiChart({ series, label: "Return by strategy" }) : h("p", {}, "No live results yet. They start after the first trading day."),
      );
    };
    draw(false);
  });
  return holder;
}

// A row of buttons where one is on.
function switcher(label, options, current, pick) {
  return h(
    "div",
    { class: "switch", role: "group", "aria-label": label },
    options.map(([v, text]) => h("button", { type: "button", "aria-pressed": String(v === current), onclick: () => pick(v) }, text)),
  );
}

// ---------- how the account is split ----------

// What a strategy's money is worth now: what it was given, plus what its real stocks have made
// or lost. Without the account it's the daily run's own figure.
function worth(row) {
  const st = realStats(row);
  return st ? st.budget + st.gain : row.sleeve_usd || 0;
}
const strategyMoney = (rows) => rows.reduce((t, r) => t + worth(r), 0);

// One box per strategy, as wide as its share, then the cash no strategy was given. The boxes
// add up to the account's value.
function moneyStrip(live) {
  const given = strategyMoney(live);
  const reserve = acct ? acct.equity - given : data.reserve_usd || 0;
  const total = given + Math.max(reserve, 0) || 1;
  const strip = h("ol", { class: "strip", "aria-label": "How the account is split" });
  for (const r of live) {
    const gain = realGain(r);
    strip.append(
      h(
        "li",
        {
          class: `seg seg-${tone(gain)}${r.status === "probation" ? " seg-probation" : ""}`,
          style: `flex-grow:${worth(r) / total}`,
        },
        h(
          "a",
          { href: `#/s/${encodeURIComponent(r.name)}` },
          h("span", { class: "seg-name" }, title(r.name)),
          h("span", { class: "seg-figs" }, r.status === "probation" ? h("span", { class: "seg-trial" }, "On trial ") : null, usd(worth(r)), h("span", { class: `seg-gain t-${tone(gain)}` }, pct(gain, 2))),
        ),
      ),
    );
  }
  if (reserve > 0.5) {
    strip.append(
      h(
        "li",
        { class: "seg seg-reserve", style: `flex-grow:${reserve / total}` },
        h("span", {}, h("span", { class: "seg-name" }, "Cash reserve"), h("span", { class: "seg-figs" }, usd(reserve))),
      ),
    );
  }
  return strip;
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

const state = () => ({ acct, history: past, saved: data });

function deskPage() {
  const cap = data.roster_cap || 8;
  const live = data.strategies.filter(isOnRoster).sort(SORTS.gain);
  const overview = accountOverview("The practice account", state);
  refreshOverview = () => overview.isConnected && overview.refresh();

  const views = {
    money: () => [
      h("p", { class: "small" }, "What each strategy's money is worth now, and its gain on the money it was given. Winners get more, up to 40%. Pick one to see its stocks."),
      liveBlock(() => moneyStrip([...live].sort(SORTS.gain))),
    ],
    table: () => [
      h("p", { class: "small" }, "Gain is on the money each strategy was given. Cash is the part it hasn't spent yet."),
      standings(live),
    ],
    graph: () => [strategyGraph(live)],
  };
  const holder = h("div");
  const head = h("div", { class: "row-between" });
  const show = (view) => {
    tradingView = view;
    head.replaceChildren(
      h("h2", { id: "trading-h" }, live.length === cap ? `The ${cap} trading now` : `${live.length} of ${cap} spots filled`),
      switcher("How to show them", [["money", "Money"], ["table", "Table"], ["graph", "Graph"]], view, (v) => {
        show(v);
        head.querySelector('[aria-pressed="true"]').focus();
      }),
    );
    holder.replaceChildren(...views[view]());
  };
  if (live.length) show(tradingView);
  else head.append(h("h2", { id: "trading-h" }, "None trading right now"));

  return [
    h(
      "div",
      { class: "hero" },
      h("h1", {}, "AI agents invent stock trading strategies. The best 8 trade this account."),
      h("div", { class: "hero-cols" }, overview, ideaField(data.strategies, (k) => `#/strategies?what=${k}`)),
    ),
    h(
      "section",
      { class: "trading", "aria-labelledby": "trading-h" },
      head,
      holder,
      live.some((r) => (r.tested || "") <= SCORES_HIDDEN)
        ? h("p", { class: "small" }, `${live.every((r) => (r.tested || "") <= SCORES_HIDDEN) ? "These" : "Some"} were picked before the evening of Dec 24, 2026, when the AI could still see past test scores, so they may look better than they are.`)
        : null,
    ),
  ];
}

// The strategies in a table, sortable by any number column; best gain first, Sharpe breaks ties.
function standings(live) {
  const body = h("tbody");
  const fillBody = () => {
    const rows = [...live].sort(SORTS[rosterSort.key]);
    if (rosterSort.dir > 0) rows.reverse();
    body.replaceChildren(
      ...rows.map((r) =>
        h(
          "tr",
          { class: "row-link", onclick: (e) => { if (!e.target.closest("a, button, .term")) location.hash = `#/s/${encodeURIComponent(r.name)}`; } },
          h("th", { scope: "row" }, strategyLink(r), stocksLine(r)),
          h("td", { class: `n strong t-${tone(realGain(r))}` }, pct(realGain(r), 2)),
          h("td", { class: `n t-${tone(realGain(r))}` }, signedUsd(profit(r), profit(r) !== null && Math.abs(profit(r)) < 100 ? 2 : 0)),
          stocksCell(r),
          h("td", { class: "n wide" }, usd(inStocks(r))),
          h("td", { class: "n wide" }, usd(cashLeft(r))),
          h("td", { class: "n wide" }, num(r.sharpe_today)),
        ),
      ),
    );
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
    sortable("profit", "In dollars", "n"),
    sortable("stocks", "Stocks", "n wide"),
    sortable("money", "In stocks", "n wide"),
    sortable("cash", "Cash", "n wide"),
    sortable("sharpe", term("sharpe"), "n wide"),
  ];
  fillBody();
  refreshStandings = () => body.isConnected && fillBody();
  return h("div", { class: "scroll" }, h("table", { class: "table" }, h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Strategy"), headCells)), body));
}

// Links saved before the page was reworked say ?status=...
const OLD_STATUS = { live: "trading", probation: "trading", bench: "waiting", retired: "retired" };

function readQuery() {
  const q = new URLSearchParams(location.hash.split("?")[1] || "");
  const what = q.get("what") || OLD_STATUS[q.get("status")] || "all";
  return { what: OUTCOMES[what] ? what : "all", family: q.get("family") || "all", q: q.get("q") || "", sort: q.get("sort") || "tested" };
}

function writeQuery(state) {
  const q = new URLSearchParams();
  if (state.what !== "all") q.set("what", state.what);
  if (state.family !== "all") q.set("family", state.family);
  if (state.q) q.set("q", state.q);
  if (state.sort !== "tested") q.set("sort", state.sort);
  const qs = q.toString();
  history.replaceState(null, "", `#/strategies${qs ? `?${qs}` : ""}`);
}

function strategies() {
  const state = readQuery();
  const all = data.strategies;
  const families = [...new Set(all.map((r) => r.family || "other"))].sort((a, b) => family(a).localeCompare(family(b)));
  const kinds = Object.keys(OUTCOMES).filter((k) => all.some((r) => outcome(r) === k));

  const tbody = h("tbody");
  const count = h("p", { class: "small count", "aria-live": "polite" });
  const sorters = {
    tested: (a, b) => (b.tested || "").localeCompare(a.tested || "") || a.name.localeCompare(b.name),
    gain: (a, b) => (b.gain_pct ?? -9) - (a.gain_pct ?? -9),
    name: (a, b) => a.name.localeCompare(b.name),
  };

  const render = () => {
    writeQuery(state);
    const needle = state.q.trim().toLowerCase();
    const rows = all
      .filter((r) => state.what === "all" || outcome(r) === state.what)
      .filter((r) => state.family === "all" || (r.family || "other") === state.family)
      .filter((r) => !needle || words(r.name).includes(needle) || (r.description || "").toLowerCase().includes(needle))
      .sort(sorters[state.sort] || sorters.tested);
    count.textContent = `Showing ${rows.length} of ${all.length}`;
    if (!rows.length) {
      const clear = () => { Object.assign(state, { what: "all", family: "all", q: "" }); syncControls(); render(); };
      tbody.replaceChildren(
        h("tr", {}, h("td", { colspan: 4, class: "none" }, "Nothing matches. ", h("button", { class: "link", type: "button", onclick: clear }, "Clear filters"))),
      );
      return;
    }
    tbody.replaceChildren(
      ...rows.map((r) =>
        h(
          "tr",
          {},
          h("th", { scope: "row" }, strategyLink(r), h("span", { class: "sub" }, family(r.family))),
          h("td", {}, whatHappened(r)),
          h(
            "td",
            { class: "n" },
            h("span", { class: `strong t-${tone(r.gain_pct)}` }, pct(r.gain_pct)),
            r.gain_source ? h("span", { class: "sub" }, r.gain_source === "live" ? "live" : "past test") : null,
          ),
          h("td", { class: "wide" }, shortDay(r.tested)),
        ),
      ),
    );
  };

  const select = (id, options, pick) => h("select", { id, onchange: (e) => { pick(e.target.value); render(); } }, options.map(([v, text]) => h("option", { value: v }, text)));
  const whatSelect = select("what", [["all", "Everything"], ...kinds.map((k) => [k, OUTCOMES[k]])], (v) => (state.what = v));
  const famSelect = select("fam", [["all", "All kinds"], ...families.map((f) => [f, family(f)])], (v) => (state.family = v));
  const sortSelect = select("sort", [["tested", "Newest first"], ["gain", "Highest gain first"], ["name", "A to Z"]], (v) => (state.sort = v));
  const search = h("input", { id: "q", type: "search", placeholder: "Name or idea", oninput: (e) => { state.q = e.target.value; render(); } });
  function syncControls() {
    whatSelect.value = state.what;
    famSelect.value = state.family;
    search.value = state.q;
    sortSelect.value = state.sort;
  }
  syncControls();
  render();

  const field = (label, control) => h("label", { class: "field" }, h("span", {}, label), control);
  return [
    h(
      "div",
      { class: "hero hero-slim" },
      h("h1", {}, "Every idea the agents had"),
      h("div", { class: "fields" }, field("What happened", whatSelect), field("Kind of idea", famSelect), field("Order", sortSelect), field("Search", search)),
    ),
    count,
    h(
      "div",
      { class: "scroll" },
      h(
        "table",
        { class: "table" },
        h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Strategy"), h("th", { scope: "col" }, "What happened"), h("th", { class: "n", scope: "col" }, term("gain")), h("th", { class: "wide", scope: "col" }, "Tested"))),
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
    ["Status", statusLabel(row.status)],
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
    facts.push(["Share of account", pct(row.weight, 0).replace("+", "")]);
  }

  const charts = h("div", { class: "charts" });
  const chartFor = (c, title, note) =>
    h(
      "section",
      { class: "chart-block" },
      h("h2", {}, title),
      h("p", { class: "small" }, note),
      lineChart({
        dates: c.dates,
        values: c.equity.map((v) => v - 1),
        format: (v, step) => pct(v, step === undefined ? 1 : stepDigits(step)),
        label: "Return",
        baseline: 0,
      }),
    );
  Promise.all([curve(row, "live"), curve(row, "backtest")]).then(([live, back]) => {
    if (live) charts.append(chartFor(live, "Live", "Since it joined, on the money it was given."));
    else if (isOnRoster(row)) {
      charts.append(
        h("section", { class: "chart-block" }, h("h2", {}, "Live"), h("p", { class: "small" }, "Starts after its first trading day.")),
      );
    }
    if (back) charts.append(chartFor(back, "Test on past prices", "The last 6 months of real prices, which it never saw while being built."));
    if (!live && !back) charts.append(h("p", { class: "small" }, "No graph for this one."));
  });

  const thesis = (row.description || "").split("\n").filter(Boolean);
  const verdict =
    row.status === "rejected" || row.status === "retired"
      ? h(
          "section",
          { class: "verdict" },
          h("h2", {}, row.status === "rejected" ? "Why it was rejected" : "Why it was retired"),
          h("p", {}, reasonText(row) || "No reason recorded."),
          row.notes && row.stage === "review"
            ? h("blockquote", {}, h("p", {}, annotate(row.notes)), h("footer", {}, "Code review agent"))
            : null,
          row.notes && (row.stage === "sandbox" || row.stage === "static")
            ? h("pre", { class: "error" }, h("code", {}, row.notes))
            : null,
        )
      : null;

  const statusHistory = (row.status_history || []).length > 1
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
    h(
      "div",
      { class: "hero hero-slim" },
      h("p", { class: "crumb" }, isOnRoster(row) ? h("a", { href: "#/" }, "Stocks") : h("a", { href: "#/strategies" }, "Every idea")),
      h("div", { class: "row-between" }, h("h1", {}, title(row.name)), liveBlock(() => h("p", { class: "big-gain" }, bigGain(row)))),
      h("dl", { class: "facts" }, facts.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v)))),
    ),
    isOnRoster(row) ? liveBlock(() => positionsBlock(row)) : null,
    verdict,
    thesis.length ? h("section", { class: "thesis" }, h("h2", {}, "The idea"), thesis.map((p) => h("p", {}, annotate(p)))) : null,
    charts,
    statusHistory,
  ].filter(Boolean);
}

// ---------- routing ----------

function route() {
  tip.hidden = true;
  const hash = location.hash.replace(/^#/, "") || "/";
  const path = hash.split("?")[0];
  let page = "roster";
  let content;
  if (path === "/options") {
    page = "options";
    content = optionsPage();
  } else if (path.startsWith("/options/s/")) {
    page = "options";
    content = optionsStrategy(decodeURIComponent(path.slice(11)));
  } else if (!data) content = [emptyState()];
  else if (path.startsWith("/s/")) {
    const name = decodeURIComponent(path.slice(3));
    page = data.strategies.some((r) => r.name === name && isOnRoster(r)) ? "roster" : "strategies";
    content = detail(name);
  } else if (path === "/strategies") {
    page = "strategies";
    content = strategies();
  } else content = deskPage();
  for (const a of document.querySelectorAll("[data-nav]")) {
    if (a.dataset.nav === page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  document.getElementById("updated").hidden = page === "options"; // it's the stock desk's time
  document.body.dataset.desk = page === "options" ? "options" : "stocks";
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
    document.getElementById("updated").textContent = `Strategies last checked ${t.toLocaleString("en-US", {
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
  savedAcct = saved;
  stockOwners = owners;
  if (!live?.url?.startsWith("https://")) return;
  liveAccountUrl = `${live.url}/stocks.account.json`;
  readPast = async () => {
    past = (await readHistory(live.url, "stocks")) || past;
    if (refreshOverview) refreshOverview();
  };
  readPast(); // the page doesn't wait for it
  try {
    acct = await getJSON(liveAccountUrl);
  } catch {
    // keep the daily copy
  }
}

// While the page is open and visible, ask for live prices every 30 seconds.
function pollLive() {
  if (!liveAccountUrl || !data) return;
  setInterval(() => document.hidden || readPast(), HISTORY_EVERY_MS);
  setInterval(async () => {
    if (document.hidden) return;
    try {
      const next = await getJSON(liveAccountUrl);
      acct = next;
      refreshLiveBlocks();
    } catch {
      // keep showing the last prices
    }
  }, LIVE_EVERY_MS);
}

start().then(pollLive);
