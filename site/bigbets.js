// Big bets on the options page: which long shots are trading, every bet they made, and every idea
// tested, with how much of its result came from one lucky win.

import { COMPANY, day, h, signedUsd, term, title, tone, usd } from "./shared.js?v=20261224q";

const times = (n) => `${n >= 10 ? Math.round(n) : n} times its cost`;

function table(heads, rows, extra = "") {
  return h(
    "div",
    { class: `scroll ${extra}` },
    h(
      "table",
      { class: "table" },
      h("thead", {}, h("tr", {}, heads.map(([text, cls]) => h("th", { scope: "col", class: cls || "" }, text)))),
      h("tbody", {}, rows),
    ),
  );
}

// "NVDA261231C00200000" -> ["NVDA", "$200 call, ends Dec 31"]
function contractParts(symbol) {
  const stock = symbol.slice(0, -15);
  const rest = symbol.slice(-15);
  const kind = rest[6] === "C" ? "call" : "put";
  const ends = day(`20${rest.slice(0, 2)}-${rest.slice(2, 4)}-${rest.slice(4, 6)}`);
  return [COMPANY[stock] || stock, `$${Number(rest.slice(7)) / 1000} ${kind}, ends ${ends}`];
}

const passedWord = (passed) => (passed ? "Passed" : "Not passed");

// How an idea did on the 6 months it never saw.
function resultCells(x) {
  const best = x.best;
  return [
    h("td", { class: `n strong t-${tone(x.end - x.start)}` }, usd(x.end)),
    h("td", { class: "n" }, `${x.to_zero} of ${x.bets}`),
    h(
      "td",
      { class: "n wide" },
      best ? usd(x.end_without_best) : usd(x.end),
      best && h("span", { class: "sub" }, `Best bet: ${times(best.times)}`),
    ),
  ];
}

function trading(roster, ideas, live) {
  const tested = Object.fromEntries((ideas?.ideas || []).map((r) => [r.name, r]));
  const now = Object.fromEntries((live?.strategies || []).map((r) => [r.name, r]));
  return table(
    [["Strategy"], ["Fake money"], ["Test result", "n"], ["Bets that lost it all", "n"], ["Without its best bet", "n wide"]],
    roster.strategies.map((r) =>
      h(
        "tr",
        {},
        h("th", { scope: "row" }, h("strong", {}, title(r.name)), h("span", { class: "sub" }, `${passedWord(r.passed)}. ${r.about}`)),
        h("td", {}, usd(now[r.name]?.cash ?? r.money), h("span", { class: "sub" }, now[r.name] ? `Not in a bet. Began with ${usd(r.money)}` : `Starts ${day(r.since).replace(/, \d+$/, "")}`)),
        ...(tested[r.name] ? resultCells(tested[r.name].unseen) : [h("td"), h("td"), h("td")]),
      ),
    ),
  );
}

function madeBets(live) {
  if (!live?.bets?.length) return null;
  const rows = [...live.bets].sort((a, b) => b.day.localeCompare(a.day)).slice(0, 20);
  return [
    h("h3", {}, "Its bets so far"),
    table(
      [["Bet"], ["Cost", "n"], ["Worth now or sold for", "n"], ["Profit", "n"]],
      rows.map((b) => {
        const [stock, what] = contractParts(b.contract);
        const back = b.value === null ? null : b.received + b.value;
        return h(
          "tr",
          {},
          h("th", { scope: "row" }, h("span", { class: "stock" }, stock), h("span", { class: "sub" }, `${b.qty} × ${what}`)),
          h("td", { class: "n" }, usd(b.paid)),
          h("td", { class: "n" }, back === null ? "No price" : usd(back), h("span", { class: "sub" }, b.left ? "Still open" : "Over")),
          h("td", { class: `n t-${tone(back === null ? 0 : back - b.paid)}` }, back === null ? "" : signedUsd(back - b.paid)),
        );
      }),
    ),
  ];
}

function allIdeas(ideas) {
  if (!ideas?.ideas?.length) return null;
  const passed = ideas.ideas.filter((r) => r.passed).length;
  return h(
    "details",
    { class: "plain-words" },
    h("summary", {}, `All ${ideas.ideas.length} Big bets ideas tested, ${passed || "none"} passed`),
    table(
      [["Idea"], ["$12,500 became", "n"], ["Bets that lost it all", "n"], ["Without its best bet", "n wide"]],
      ideas.ideas.map((r) =>
        h(
          "tr",
          {},
          h("th", { scope: "row" }, h("strong", {}, title(r.name)), h("span", { class: "sub" }, `${passedWord(r.passed)}. ${r.thesis}`)),
          ...resultCells(r.unseen),
        ),
      ),
    ),
  );
}

export function bigBets(roster, ideas, status) {
  if (!roster?.strategies?.length && !ideas?.ideas?.length) return null;
  const live = status?.bigbets;
  return [
    h("h2", {}, "Big bets"),
    h(
      "p",
      { class: "small" },
      "Long shots with fake money of their own. They buy ",
      term("option", "options"),
      " that only pay if a stock moves a lot, fast. Most bets lose everything they cost, and a rare one pays many times over. Test results start with $12,500 and cover the last 6 months.",
    ),
    roster?.strategies?.length ? trading(roster, ideas, live) : null,
    ...(madeBets(live) || []),
    allIdeas(ideas),
  ];
}
