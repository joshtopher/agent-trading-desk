// The options desk's pages. Reads data/options/strategies.json (written by its daily run) and
// the trading program's status file, which that program saves every 10 minutes to the
// options-live branch. Each page fills in once its data arrives.

import { bigBets } from "./bigbets.js?v=20261224q";
import { accountOverview, ideaField, OUTCOMES, outcome, readHistory, shortDay } from "./overview.js?v=20261224q";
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
  statusLabel,
  stepDigits,
  term,
  title,
  tone,
  usd,
  words,
} from "./shared.js?v=20261224q";

const RAW = "https://raw.githubusercontent.com/joshtopher/agent-trading-desk";
const LIVE = `${RAW}/main/site/data/options/`;
const LOCAL = "data/options/";
const STATUS_URL = `${RAW}/options-live/status.json`;
const TRIALS_URL = `${RAW}/main/runs/options/trials.json`; // strategies trading without a pass
const BIG_BETS_URL = `${RAW}/main/runs/bigbets/roster.json`;
const BIG_IDEAS_URL = `${RAW}/main/site/data/bigbets/ideas.json`;
const STALE_MIN = 25; // the program saves every 10 minutes while the market is open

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
      account(both).catch(() => [null, null]),
      ...[TRIALS_URL, BIG_BETS_URL, BIG_IDEAS_URL].map((url) => getJSON(url + minute).catch(() => null)),
    ]).then(([data, status, [acct, history], trials, roster, big]) => [data, status, acct, history, { trials, roster, big }]);
    setTimeout(() => (loaded = null), 60_000); // read again after a minute
  }
  return loaded;
}

// The desk's own practice account and its past: live from the price service, else the last daily
// run's copy.
async function account(both) {
  const { url } = (await both("../live.json")) || {};
  if (url?.startsWith("https://")) {
    try {
      return await Promise.all([getJSON(`${url}/account?desk=options`), readHistory(url, "options")]);
    } catch {
      // use the daily copy
    }
  }
  return [await both("account.json"), null];
}

// A section that `build(data, status, account)` fills once the data is here.
function later(build, note = null) {
  const box = h("div", {}, note && h("p", {}, note));
  load()
    .then((all) => box.replaceChildren(...[build(...all)].flat().filter(Boolean)))
    .catch(() => box.replaceChildren(h("p", { class: "small" }, "Couldn't load this. Refresh to try again.")));
  return box;
}

const link = (row) => h("a", { class: "name", href: `#/options/s/${encodeURIComponent(row.name)}` }, title(row.name));

// What the trading program is doing, in one line.
function tradingLine(status, starts) {
  if (!status && starts) return `Starts trading with fake money on ${day(starts)}.`;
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
  if (!live.length) return null;
  const profits = Object.fromEntries((status?.strategies || []).map((x) => [x.name, x.closed_profit + x.open_profit]));
  return [
    h("h2", {}, "Passed every check"),
    h("p", { class: "small" }, "Test gain is on the last 6 months of real prices, which the strategy never saw while it was built."),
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
          live.map((r) =>
            h(
              "tr",
              {},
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

// Strategies that failed a check but trade anyway, to see how they do.
function onTrial(data, status, trials) {
  if (!trials?.strategies?.length) return null;
  const live = Object.fromEntries((status?.strategies || []).map((x) => [x.name, x]));
  const tested = Object.fromEntries((data?.strategies || []).map((r) => [r.name, r]));
  return [
    h("h2", {}, "On trial"),
    h("p", { class: "small" }, "These didn't pass every check. They trade anyway, with a share of the fake money each, to see how they really do."),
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
            h("th", { scope: "col" }, "Strategy"),
            h("th", { class: "n", scope: "col" }, term("backtest", "Test gain")),
            h("th", { class: "n", scope: "col" }, "Profit so far"),
            h("th", { class: "n wide", scope: "col" }, "Money"),
            h("th", { class: "n wide", scope: "col" }, "Stops if it loses"),
          ),
        ),
        h(
          "tbody",
          {},
          trials.strategies.map((t) => {
            const now = live[t.name];
            const profit = now ? now.closed_profit + now.open_profit : null;
            const gain = tested[t.name]?.backtest_gain_pct;
            return h(
              "tr",
              {},
              h("th", { scope: "row" }, link(t), h("span", { class: "sub" }, `Not passed. ${t.about}`)),
              h("td", { class: `n gain t-${tone(gain)}` }, pct(gain)),
              h("td", { class: `n t-${tone(profit)}` }, now ? signedUsd(profit) : `Starts ${shortDay(t.since)}`, now && h("span", { class: "sub" }, now.stopped ? "Stopped" : `${now.trades} ${now.trades === 1 ? "trade" : "trades"}`)),
              h("td", { class: "n wide" }, usd(t.money)),
              h("td", { class: "n wide" }, usd(t.money * t.stop)),
            );
          }),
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
                  h("th", { scope: "row" }, h("span", { class: "stock" }, COMPANY[p.symbol] || p.symbol), h("span", { class: "sub" }, title(p.strategy))),
                  h("td", {}, `${p.qty} × ${KIND[p.kind]?.[0] || words(p.kind)}`, h("span", { class: "sub" }, p.contracts.map(contractWords).join(", "))),
                  p.expiry ? h("td", {}, daysLeft(p.days_left), h("span", { class: "sub" }, day(p.expiry))) : h("td", {}, "Shares only"),
                  h("td", { class: "wide" }, p.paid >= 0 ? `Paid ${usd(p.paid)}` : `Got ${usd(-p.paid)} up front`),
                  h("td", { class: `n t-${tone(p.profit)}` }, signedUsd(p.profit)),
                ),
              ),
            ),
          ),
        )
      : h("p", { class: "small" }, "Nothing open right now."),
  ];
}

function ideas(data, trials) {
  const trying = new Set((trials?.strategies || []).map((t) => t.name));
  const off = data.strategies.filter((r) => !isOnRoster(r) && !trying.has(r.name)).sort((a, b) => (b.tested || "").localeCompare(a.tested || ""));
  if (!off.length) return null;
  return h(
    "details",
    { class: "plain-words" },
    h("summary", {}, `${off.length} ideas that aren't trading`),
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
            h("th", { scope: "col" }, "Strategy"),
            h("th", { scope: "col" }, "What happened"),
            h("th", { class: "n", scope: "col" }, term("backtest", "Test gain")),
            h("th", { class: "wide", scope: "col" }, "Tested"),
          ),
        ),
        h(
          "tbody",
          {},
          off.map((r) =>
            h(
              "tr",
              {},
              h("th", { scope: "row" }, link(r), h("span", { class: "sub" }, KIND[r.structure]?.[0] || family(r.family))),
              h("td", {}, OUTCOMES[outcome(r)], h("span", { class: "sub" }, reasonText(r, true))),
              h("td", { class: `n strong t-${tone(r.backtest_gain_pct)}` }, pct(r.backtest_gain_pct)),
              h("td", { class: "wide" }, shortDay(r.tested)),
            ),
          ),
        ),
      ),
    ),
  );
}

export function optionsPage() {
  return [
    h(
      "div",
      { class: "hero" },
      h("h1", {}, "The same agents, trading ", term("option", "options"), " in an account of their own."),
      later((data, status, acct, history, extra) =>
        h(
          "div",
          { class: "hero-cols" },
          h("div", {}, accountOverview("The options practice account", () => ({ acct, history, saved: data })), h("p", { class: "small" }, tradingLine(status, (extra.trials || extra.roster)?.strategies[0]?.since))),
          data ? ideaField(data.strategies, null, "It has to pass every check, or be picked for a trial, to trade.") : null,
        ),
        "Loading the latest results.",
      ),
    ),
    h("section", {}, later((data, status) => (data ? standings(data, status) : h("p", {}, "Results show up after the first daily run.")))),
    h("section", {}, later((data, status, acct, history, extra) => onTrial(data, status, extra.trials))),
    h("section", {}, later((_, status) => openContracts(status))),
    h("section", {}, later((data, status, acct, history, extra) => bigBets(extra.roster, extra.big, status))),
    h("section", {}, later((data, status, acct, history, extra) => (data ? ideas(data, extra.trials) : null))),
    h(
      "details",
      { class: "plain-words" },
      h("summary", {}, "What's an option?"),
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
  ];
}

export function optionsStrategy(name) {
  const find = (data) => data?.strategies.find((r) => r.name === name);
  return [
    h(
      "div",
      { class: "hero hero-slim" },
      h("p", { class: "crumb" }, h("a", { href: "#/options" }, "Options")),
      h(
        "div",
        { class: "row-between" },
        h("h1", {}, title(name)),
        later((data) => {
          const g = find(data)?.backtest_gain_pct;
          return h(
            "p",
            { class: "big-gain" },
            g === null || g === undefined
              ? h("span", { class: "big-cap" }, "No result")
              : [h("span", { class: `big-n t-${tone(g)}` }, pct(g)), h("span", { class: "big-cap" }, "in its test on past prices")],
          );
        }),
      ),
      later((data) => find(data) && factList(find(data))),
    ),
    later((data) => body(find(data))),
  ];
}

function factList(row) {
  const kind = KIND[row.structure];
  const facts = [
    ["Status", statusLabel(row.status)],
    [term("family", "Kind of idea"), family(row.family)],
    ...(kind ? [["Holds", kind[0]]] : []),
    ["Tested", day(row.tested)],
    [term("sharpe", "Test Sharpe"), num(row.backtest_sharpe)],
    ...(row.sleeve_usd ? [["Money", usd(row.sleeve_usd)]] : []),
  ];
  return h("dl", { class: "facts" }, facts.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v))));
}

function body(row) {
  if (!row) return h("p", {}, "No strategy has that name.");
  const kind = KIND[row.structure];
  const chart = h("section", { class: "chart-block" });
  if ((row.curves || []).includes("backtest")) {
    const file = `curves/${encodeURIComponent(row.name)}.backtest.json`;
    getJSON(LIVE + file)
      .catch(() => getJSON(LOCAL + file))
      .then((c) =>
        chart.append(
          h("h2", {}, "Test on past prices"),
          h("p", { class: "small" }, "The last 6 months of real option prices, which it never saw while being built. Costs included."),
          lineChart({
            dates: c.dates,
            values: c.equity.map((v) => v - 1),
            format: (v, step) => pct(v, step === undefined ? 1 : stepDigits(step)),
            label: "Return",
            baseline: 0,
          }),
        ),
      )
      .catch(() => chart.append(h("p", { class: "small" }, "No graph for this one.")));
  }
  const why = row.status === "rejected" || row.status === "retired";
  return [
    why
      ? h(
          "section",
          { class: "verdict" },
          h("h2", {}, row.status === "rejected" ? "Why it was rejected" : "Why it was retired"),
          h("p", {}, reasonText(row) || "No reason recorded."),
          row.notes && row.stage === "review"
            ? h("blockquote", {}, h("p", {}, annotate(row.notes)), h("footer", {}, "Code review agent"))
            : null,
        )
      : null,
    h(
      "section",
      { class: "thesis" },
      h("h2", {}, "The idea"),
      (row.description || "").split("\n").filter(Boolean).map((p) => h("p", {}, annotate(p))),
      kind ? h("p", { class: "small" }, `${kind[0]}: ${kind[1]}`) : null,
    ),
    chart,
  ];
}
