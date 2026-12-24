// The options desk's pages. Reads data/options/strategies.json (written by its daily run) and
// the trading program's status file, which that program saves every 5 minutes to the
// options-live branch. Each page fills in once its data arrives.

import {
  annotate,
  COMPANY,
  day,
  family,
  getJSON,
  h,
  isOnRoster,
  lineChart,
  num,
  pct,
  reasonText,
  signedUsd,
  statusTag,
  stepDigits,
  term,
  tone,
  usd,
  words,
} from "./shared.js?v=20261224f";

const RAW = "https://raw.githubusercontent.com/joshtopher/agent-trading-desk";
const LIVE = `${RAW}/main/site/data/options/`;
const LOCAL = "data/options/";
const STATUS_URL = `${RAW}/options-live/status.json`;
const STALE_MIN = 20; // the program saves every 5 minutes while the market is open

// Each kind of position in plain words.
const KIND = {
  long_call: ["Bought call", "Gains if the stock rises soon. Can lose what it paid."],
  long_put: ["Bought put", "Gains if the stock falls soon. Can lose what it paid."],
  bull_call_spread: ["Call spread", "Gains if the stock rises, up to a limit. Can lose what it paid."],
  bear_put_spread: ["Put spread", "Gains if the stock falls, up to a limit. Can lose what it paid."],
  bull_put_spread: ["Sold put spread", "Paid up front. Keeps it if the stock doesn't fall much."],
  bear_call_spread: ["Sold call spread", "Paid up front. Keeps it if the stock doesn't rise much."],
  straddle: ["Straddle", "Bought a call and a put. Gains on a big move either way."],
  iron_condor: ["Iron condor", "Paid up front. Keeps it if the stock stays in a range."],
  covered_call: ["Covered call", "Owns 100 shares and is paid for agreeing to sell them higher."],
  cash_secured_put: ["Cash-backed put", "Paid for agreeing to buy 100 shares at a lower price."],
};

let loaded = null;

function load() {
  if (!loaded) {
    const minute = `?t=${Math.floor(Date.now() / 60000)}`;
    const both = (file) =>
      getJSON(LIVE + file + minute).catch(() => getJSON(LOCAL + file).catch(() => null));
    loaded = Promise.all([
      both("strategies.json"),
      getJSON(STATUS_URL + minute).catch(() => null),
      account(both).catch(() => null),
    ]);
    setTimeout(() => (loaded = null), 60_000); // read again after a minute
  }
  return loaded;
}

// The desk's own practice account: live from the price service, else the last daily run's copy.
async function account(both) {
  const { url } = (await both("../live.json")) || {};
  if (url?.startsWith("https://")) {
    try {
      return await getJSON(`${url}/account?desk=options`);
    } catch {
      // use the daily copy
    }
  }
  return both("account.json");
}

function accountLine(acct) {
  if (!acct?.equity) return null;
  const n = acct.positions.length;
  return `The account holds ${usd(acct.equity)}${n ? `, with ${n} open ${n === 1 ? "contract" : "contracts"}` : ", all in cash"}.`;
}

// A section that shows a short note until `build(data, status, account)` can fill it.
function later(build) {
  const box = h("div", {}, h("p", { class: "note" }, "Loading."));
  load()
    .then(([data, status, acct]) => box.replaceChildren(...[build(data, status, acct)].flat().filter(Boolean)))
    .catch(() => box.replaceChildren(h("p", { class: "note" }, "Couldn't load this. Refresh to try again.")));
  return box;
}

const link = (row) => h("a", { class: "name", href: `#/options/s/${encodeURIComponent(row.name)}` }, words(row.name));

// What the trading program is doing, in one line.
function tradingLine(status) {
  if (!status) return "Not trading yet. The agents are testing ideas on real past option prices.";
  const minutes = (Date.now() - new Date(status.updated)) / 60000;
  const when = new Date(status.updated).toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
    timeZone: "America/New_York",
  });
  if (status.mode === "stopped") return `Paused with the off switch. Last update ${when} New York time.`;
  const what = status.mode === "paper" ? "Trading with paper money" : "Practicing: it decides every minute but sends no orders";
  return minutes > STALE_MIN ? `${what}. Last update ${when} New York time.` : `${what}. Updated ${when} New York time.`;
}

function standings(data, status) {
  const live = data.strategies.filter(isOnRoster).sort((a, b) => (b.sharpe_today ?? -99) - (a.sharpe_today ?? -99));
  if (!live.length) {
    return [
      h("h2", {}, "Standings"),
      h("p", { class: "note" }, "No strategy has passed every check yet. The first one that does shows up here."),
    ];
  }
  const profits = Object.fromEntries((status?.strategies || []).map((x) => [x.name, x.closed_profit + x.open_profit]));
  return [
    h("h2", {}, "Standings"),
    h("p", { class: "note" }, "Test gain is on the last 6 months of real prices, which the strategy never saw while it was built."),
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
            h("th", { class: "n", scope: "col" }, term("backtest", "Test gain")),
            h("th", { class: "n", scope: "col" }, term("sharpe")),
            h("th", { class: "n wide", scope: "col" }, "Money"),
            h("th", { class: "n wide", scope: "col" }, "Profit"),
          ),
        ),
        h(
          "tbody",
          {},
          live.map((r, i) =>
            h(
              "tr",
              {},
              h("td", { class: "pos" }, String(i + 1)),
              h("th", { scope: "row" }, link(r), h("span", { class: "sub" }, family(r.family))),
              h("td", { class: `n gain t-${tone(r.backtest_gain_pct)}` }, pct(r.backtest_gain_pct)),
              h("td", { class: "n" }, num(r.sharpe_today)),
              h("td", { class: "n wide" }, usd(r.sleeve_usd)),
              h("td", { class: `n wide t-${tone(profits[r.name])}` }, signedUsd(profits[r.name])),
            ),
          ),
        ),
      ),
    ),
  ];
}

// "SPY240315C00510000" -> "$510 call"
function contractWords(symbol) {
  const strike = Number(symbol.slice(-8)) / 1000;
  return `$${strike} ${symbol.at(-9) === "C" ? "call" : "put"}`;
}

const daysLeft = (n) => (n <= 0 ? "Last day" : n === 1 ? "1 day left" : `${n} days left`);

function openContracts(status) {
  if (!status) return null;
  const rows = status.positions || [];
  return [
    h("h2", {}, "Open contracts"),
    rows.length
      ? h(
          "div",
          { class: "scroll holdings" },
          h(
            "table",
            { class: "table" },
            h(
              "thead",
              {},
              h(
                "tr",
                {},
                h("th", { scope: "col" }, "Stock"),
                h("th", { scope: "col" }, "What it holds"),
                h("th", { scope: "col" }, term("expiry", "Ends")),
                h("th", { class: "wide", scope: "col" }, "Cost"),
                h("th", { class: "n", scope: "col" }, "Profit"),
              ),
            ),
            h(
              "tbody",
              {},
              rows.map((p) =>
                h(
                  "tr",
                  {},
                  h("th", { scope: "row" }, h("span", { class: "stock" }, COMPANY[p.symbol] || p.symbol), h("span", { class: "sub" }, words(p.strategy))),
                  h("td", {}, `${p.qty} × ${KIND[p.kind]?.[0] || words(p.kind)}`, h("span", { class: "sub" }, p.contracts.map(contractWords).join(", "))),
                  h("td", {}, daysLeft(p.days_left), h("span", { class: "sub" }, day(p.expiry))),
                  h("td", { class: "wide" }, p.paid >= 0 ? `Paid ${usd(p.paid)}` : `Got ${usd(-p.paid)} up front`),
                  h("td", { class: `n t-${tone(p.profit)}` }, signedUsd(p.profit)),
                ),
              ),
            ),
          ),
        )
      : h("p", { class: "note" }, "Nothing open right now."),
  ];
}

function ideas(data) {
  const off = data.strategies.filter((r) => !isOnRoster(r)).sort((a, b) => (b.tested || "").localeCompare(a.tested || ""));
  if (!off.length) return null;
  return [
    h("h2", {}, "Other ideas tried"),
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
            h("th", { class: "n", scope: "col" }, term("backtest", "Test gain")),
            h("th", { class: "wide", scope: "col" }, "Why"),
          ),
        ),
        h(
          "tbody",
          {},
          off.map((r) =>
            h(
              "tr",
              {},
              h("th", { scope: "row" }, link(r), h("span", { class: "sub" }, family(r.family)), h("span", { class: "why why-inline" }, reasonText(r))),
              h("td", {}, statusTag(r)),
              h("td", { class: `n gain t-${tone(r.backtest_gain_pct)}` }, pct(r.backtest_gain_pct)),
              h("td", { class: "wide why" }, reasonText(r)),
            ),
          ),
        ),
      ),
    ),
  ];
}

export function optionsPage() {
  return [
    h(
      "section",
      { class: "lede" },
      h(
        "div",
        { class: "lede-text" },
        h("h1", {}, "The options desk"),
        h(
          "p",
          {},
          "The same AI agents, trading ",
          term("option", "options"),
          " instead of stocks, all day long and in their own practice account.",
        ),
        later((_, status, acct) => [h("p", {}, tradingLine(status)), accountLine(acct) && h("p", {}, accountLine(acct))]),
      ),
    ),
    h("section", {}, later((data, status) => (data ? standings(data, status) : h("p", { class: "note" }, "Results show up after the first daily run.")))),
    h("section", {}, later((_, status) => openContracts(status))),
    h(
      "section",
      {},
      h("h2", {}, "Options in plain words"),
      h(
        "p",
        {},
        "An option is a contract to buy or sell 100 shares of a stock at a set price (the ",
        term("strike", "strike"),
        ") until a set date (the ",
        term("expiry", "expiry"),
        "). A ",
        term("call", "call"),
        " gains when the stock rises, a ",
        term("put", "put"),
        " when it falls. Buying one can lose only what it cost. Selling one pays up front, but the seller has to pay out if the stock moves the wrong way.",
      ),
    ),
    h("section", {}, later((data) => (data ? ideas(data) : null))),
  ];
}

export function optionsStrategy(name) {
  return [
    h("p", { class: "crumb" }, h("a", { href: "#/options" }, "The options desk")),
    h(
      "section",
      { class: "detail-head" },
      h("div", {}, h("h1", {}, words(name)), h("p", { class: "code-name" }, h("code", {}, name))),
      later((data) => {
        const row = data?.strategies.find((r) => r.name === name);
        if (!row) return null;
        const g = row.backtest_gain_pct;
        return h(
          "p",
          { class: "big-gain" },
          g === null || g === undefined
            ? h("span", { class: "big-cap" }, "No result")
            : [h("span", { class: `big-n t-${tone(g)}` }, pct(g)), h("span", { class: "big-cap" }, "in its backtest")],
        );
      }),
    ),
    later((data) => body(data?.strategies.find((r) => r.name === name))),
  ];
}

function body(row) {
  if (!row) return h("p", { class: "note" }, "No strategy has that name.");
  const kind = KIND[row.structure];
  const facts = [
    ["Status", statusTag(row)],
    ["Kind of idea", family(row.family)],
    ...(kind ? [["Holds", kind[0]]] : []),
    ["Tested", day(row.tested)],
    [term("sharpe", "Test Sharpe"), num(row.backtest_sharpe)],
    ...(row.sleeve_usd ? [["Money", usd(row.sleeve_usd)]] : []),
  ];
  const chart = h("section", { class: "chart-block" });
  if ((row.curves || []).includes("backtest")) {
    const file = `curves/${encodeURIComponent(row.name)}.backtest.json`;
    getJSON(LIVE + file)
      .catch(() => getJSON(LOCAL + file))
      .then((c) =>
        chart.append(
          h("h2", {}, "Backtest"),
          h("p", { class: "note" }, "The last 6 months of real option prices, which it never saw while being built. Costs included."),
          lineChart({
            dates: c.dates,
            values: c.equity.map((v) => v - 1),
            format: (v, step) => pct(v, step === undefined ? 1 : stepDigits(step)),
            label: "Return",
            baseline: 0,
          }),
        ),
      )
      .catch(() => chart.append(h("p", { class: "note" }, "No graph for this one.")));
  }
  const why = row.status === "rejected" || row.status === "retired";
  return h(
    "div",
    { class: "detail-body" },
    h(
      "div",
      { class: "detail-main" },
      h(
        "section",
        { class: "thesis" },
        h("h2", {}, "The idea"),
        (row.description || "").split("\n").filter(Boolean).map((p) => h("p", {}, annotate(p))),
        kind ? h("p", { class: "note" }, `${kind[0]}: ${kind[1]}`) : null,
      ),
      chart,
      why
        ? h(
            "section",
            { class: "verdict" },
            h("h2", {}, row.status === "rejected" ? "Why it was rejected" : "Why it was retired"),
            h("p", { class: "verdict-main" }, reasonText(row) || "No reason recorded."),
            row.notes && row.stage === "review"
              ? h("blockquote", {}, h("p", {}, annotate(row.notes)), h("footer", {}, "Code review agent"))
              : null,
          )
        : null,
    ),
    h("aside", { class: "detail-side" }, h("dl", { class: "facts" }, facts.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]))),
  );
}
