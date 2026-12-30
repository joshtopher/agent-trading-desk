// The top of each desk's page: what its practice account is worth, today's gain, the gain since
// it started, a growth graph with a period picker next to the market's, and every idea the
// agents had. Every figure says which days it covers.

import { day, getJSON, h, niceStep, pct, s, signedUsd, stepDigits, term, tip, tone, usd } from "./shared.js?v=20261224q";

const NY = "America/New_York";
export const nyDate = (when) => new Date(when).toLocaleDateString("en-CA", { timeZone: NY });
const nyTime = (when) => new Date(when).toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit", timeZone: NY });
export const shortDay = (iso) => day(iso).replace(/, \d{4}$/, "");
const DAY_MS = 86_400_000;
const daysBetween = (a, b) => Math.round((Date.parse(b) - Date.parse(a)) / DAY_MS);

const FUNDS = [
  { fund: "SPY", name: "S&P 500", term: "sp500", cls: "sp" },
  { fund: "QQQ", name: "Nasdaq 100", term: "nasdaq", cls: "nq" },
];

// A period opens once the account is older than the one before it, so no two show the same days
// for long, and none pretends to a past the account doesn't have.
const PERIODS = [
  { key: "1d", label: "1 day", days: 1, after: 0 },
  { key: "1w", label: "1 week", days: 7, after: 1 },
  { key: "1m", label: "1 month", days: 30, after: 7 },
  { key: "3m", label: "3 months", days: 91, after: 30 },
  { key: "1y", label: "1 year", days: 365, after: 91 },
  { key: "all", label: "All", days: Infinity, after: 0 },
];

// ---------- the numbers ----------

// The day the account started trading. Desks that save it pass it in; else it's the day before
// the account's value first moved. Null: it has never held anything.
function startDate(state) {
  const saved = state.saved?.account?.[0]?.date;
  if (saved) return saved;
  const { t, equity } = state.history?.days || { t: [], equity: [] };
  const i = equity.findIndex((v) => Math.abs(v - equity[0]) > 0.005);
  if (i > 0) return t[i - 1];
  const moved = state.acct?.equity && equity.length && Math.abs(state.acct.equity - equity.at(-1)) > 0.005;
  return moved ? t.at(-1) : null;
}

// The last value on or before a day (or strictly before it).
function valueAt(days, key, date, before = false) {
  let out = null;
  days.t.forEach((d, i) => {
    if ((before ? d < date : d <= date) && days[key]?.[i] != null) out = days[key][i];
  });
  return out;
}

// {points: [{at, label, equity, SPY, QQQ}], base: {equity, SPY, QQQ}, from, to}, or null when
// the period can't be shown.
export function stretch(state, key, today = nyDate(Date.now())) {
  const period = PERIODS.find((p) => p.key === key);
  const { acct, history, saved } = state;
  const start = startDate(state);
  if (!start) return null;
  const live = acct?.source === "live" ? { equity: acct.equity, ...(acct.market || {}) } : null;
  const read = (part, i) => ({ equity: part.equity[i], SPY: part.SPY?.[i] ?? null, QQQ: part.QQQ?.[i] ?? null });

  if (!history?.days?.t?.length) {
    // No price service: the daily run's own values, which only cover the whole stretch.
    if (key !== "all" || !saved?.account?.length) return null;
    const fund = (f) => saved.market?.find((m) => m.fund === f)?.closes;
    const points = saved.account.map((a, i) => ({
      at: a.date, date: a.date, label: day(a.date), equity: a.equity, SPY: fund("SPY")?.[i] ?? null, QQQ: fund("QQQ")?.[i] ?? null,
    }));
    return { points, base: points[0], from: start, to: points.at(-1).at, daily: true };
  }

  const { days } = history;
  const baseBefore = (date) => ({
    equity: valueAt(days, "equity", date, true),
    SPY: valueAt(days, "SPY", date, true),
    QQQ: valueAt(days, "QQQ", date, true),
  });
  const moment = (sec) => `${shortDay(nyDate(sec * 1000))}, ${nyTime(sec * 1000)}`;
  const within = (part, from) =>
    part.t
      .map((t, i) => ({ at: t, date: nyDate(t * 1000), label: moment(t), ...read(part, i) }))
      .filter((p) => p.date >= from);

  let points;
  let from;
  let base;
  if (key === "1d") {
    if (!history.day?.t?.length) return null;
    const session = nyDate(history.day.t.at(-1) * 1000);
    points = within(history.day, session);
    from = session;
    base = baseBefore(session);
    if (base.equity === null) return null;
  } else {
    const earliest = new Date(Date.parse(today) - period.days * DAY_MS);
    from = Number.isFinite(period.days) && earliest.toISOString().slice(0, 10) > start ? earliest.toISOString().slice(0, 10) : start;
    base = baseBefore(from);
    if (base.equity === null) base = { equity: valueAt(days, "equity", start), SPY: valueAt(days, "SPY", start), QQQ: valueAt(days, "QQQ", start) };
    const fine = history.week?.t?.length ? within(history.week, from) : [];
    // The broker keeps every 15 minutes of the last week, and one value a day before that.
    if (daysBetween(from, today) <= 7 && fine.length) points = fine;
    else points = days.t.map((t, i) => ({ at: t, date: t, label: day(t), ...read(days, i) })).filter((p) => p.date >= from);
  }
  // The newest prices, so the graph ends on the same number as the total above it.
  if (live && points.length) {
    const now = { ...live, SPY: live.SPY ?? points.at(-1).SPY, QQQ: live.QQQ ?? points.at(-1).QQQ };
    const last = points.at(-1);
    if (typeof last.at === "string") {
      const date = history.day?.t?.length ? nyDate(history.day.t.at(-1) * 1000) : last.date;
      if (date === last.date) points.pop();
      points.push({ at: date, date, label: day(date), ...now });
    } else points[points.length - 1] = { ...last, ...now };
  }
  if (!points.length) return null;
  return { points, base, from, to: points.at(-1).date };
}

// The last market day's gain in dollars and percent, and which day that is.
export function dayGain(state) {
  const one = stretch(state, "1d");
  if (one) {
    const gain = one.points.at(-1).equity - one.base.equity;
    return { gain, share: gain / one.base.equity, date: one.to };
  }
  const { acct } = state;
  if (!acct?.last_equity || !startDate(state)) return null;
  const gain = acct.equity - acct.last_equity;
  return { gain, share: gain / acct.last_equity, date: nyDate(acct.updated) };
}

export function openPeriods(state, today = nyDate(Date.now())) {
  const start = startDate(state);
  const age = start ? daysBetween(start, today) : 0;
  return PERIODS.map((p) => ({ ...p, open: age > p.after && Boolean(stretch(state, p.key, today)) }));
}

// ---------- the graph ----------

function growthGraph(part, periodLabel) {
  const width = document.getElementById("main").clientWidth || 900;
  const wide = width > 900;
  const W = Math.round(wide ? Math.min(760, width * 0.62) : Math.max(320, width));
  const H = wide ? 250 : 210;
  const pad = { t: 12, r: 8, b: 26, l: 52 };
  const lines = [
    ...FUNDS.map((f) => ({ ...f, key: f.fund })),
    { key: "equity", name: "This account", cls: "me" },
  ].filter((l) => part.base[l.key] && part.points.every((p) => p[l.key] != null));
  const grown = lines.map((l) => [0, ...part.points.map((p) => p[l.key] / part.base[l.key] - 1)]);
  const all = grown.flat();
  const lo = Math.min(...all);
  const hi = Math.max(...all);
  const step = niceStep(Math.max(hi - lo, 0.002), 4);
  const y0 = Math.floor(lo / step - 0.02) * step;
  const y1 = Math.ceil(hi / step + 0.02) * step;
  const n = part.points.length;
  // While the market is open, today's line stops partway, where the day has got to.
  const intraday = typeof part.points[0].at === "number";
  const slots = intraday && part.from === part.to && Date.now() / 1000 - part.points.at(-1).at < 1800 ? Math.max(n, 78) : n;
  const x = (i) => pad.l + (i / Math.max(slots, 1)) * (W - pad.l - pad.r);
  const y = (v) => pad.t + (1 - (v - y0) / (y1 - y0)) * (H - pad.t - pad.b);

  const svg = s("svg", {
    viewBox: `0 0 ${W} ${H}`,
    class: "growth",
    role: "img",
    "aria-label": `${periodLabel}. ${lines.map((l, k) => `${l.name} ${pct(grown[k].at(-1), 2)}`).join(", ")}`,
  });
  for (let k = 0; y0 + k * step <= y1 + step / 2; k++) {
    const v = y0 + k * step;
    svg.append(s("line", { x1: pad.l, x2: W - pad.r, y1: y(v), y2: y(v), class: Math.abs(v) < step / 100 ? "zero" : "grid" }));
    const t = s("text", { x: pad.l - 8, y: y(v) + 4, class: "axis", "text-anchor": "end" });
    t.textContent = pct(v, stepDigits(step));
    svg.append(t);
  }
  // Names under the graph: hours for one day, else days.
  const names = [];
  part.points.forEach((p, i) => {
    if (part.from === part.to) {
      if ((p.at / 60) % 60 === 0) names.push([i + 1, nyTime(p.at * 1000).replace(":00", "")]);
    } else if (!i || p.date !== part.points[i - 1].date) names.push([i + 1, shortDay(p.date)]);
  });
  const every = Math.ceil(names.length / (W < 500 ? 4 : 6));
  names.forEach(([i, text], k) => {
    if (k % every || x(i) > W - 40) return;
    const t = s("text", { x: x(i), y: H - 6, class: "axis" });
    t.textContent = text;
    svg.append(t);
  });
  lines.forEach((l, k) => {
    const d = grown[k].map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
    svg.append(s("path", { d, class: `g-line g-${l.cls}` }));
    svg.append(s("circle", { cx: x(n), cy: y(grown[k].at(-1)), r: l.cls === "me" ? 5 : 3.5, class: `g-end g-${l.cls}` }));
  });
  const cross = s("line", { y1: pad.t, y2: H - pad.b, class: "cross", visibility: "hidden" });
  const hit = s("rect", { x: pad.l, y: 0, width: W - pad.l - pad.r, height: H, class: "hit" });
  svg.append(cross, hit);
  hit.addEventListener("pointermove", (evt) => {
    const box = svg.getBoundingClientRect();
    const px = ((evt.clientX - box.left) / box.width) * W;
    const i = Math.max(1, Math.min(n, Math.round(((px - pad.l) / (W - pad.l - pad.r)) * slots)));
    cross.setAttribute("x1", x(i));
    cross.setAttribute("x2", x(i));
    cross.setAttribute("visibility", "visible");
    const p = part.points[i - 1];
    tip.replaceChildren(
      h("span", { class: "tip-date" }, p.label),
      h("strong", {}, usd(p.equity)),
      ...lines
        .map((l, k) => [l, grown[k][i]])
        .reverse()
        .map(([l, v]) => h("span", { class: "tip-row" }, h("span", {}, l.name), h("strong", {}, pct(v, 2)))),
    );
    tip.hidden = false;
    tip.style.left = `${Math.max(8, Math.min(window.innerWidth - tip.offsetWidth - 8, evt.clientX + 14))}px`;
    tip.style.top = `${evt.clientY + window.scrollY - tip.offsetHeight - 12}px`;
  });
  hit.addEventListener("pointerleave", () => {
    cross.setAttribute("visibility", "hidden");
    tip.hidden = true;
  });
  return svg;
}

// ---------- the account ----------

const gainLine = (gain, share, when) =>
  h("p", { class: "gain-line" }, h("strong", { class: `t-${tone(share)}` }, `${signedUsd(gain, Math.abs(gain) < 1000 ? 2 : 0)} (${pct(share, 2)})`), " ", when);

let chosen = "all";

// `state()` answers {acct, history, saved}. Redraws itself through the element's refresh().
export function accountOverview(title, state) {
  const box = h("section", { class: "overview", "aria-label": title });
  const draw = () => {
    const now = state();
    const { acct, saved } = now;
    const equity = acct?.equity ?? saved?.account?.at(-1)?.equity;
    const parts = [h("h2", {}, title)];
    if (equity === undefined) {
      box.replaceChildren(...parts, h("p", {}, "Its value shows up after the next daily run."));
      return;
    }
    parts.push(h("p", { class: "worth" }, usd(equity)));
    const start = startDate(now);
    if (!start) {
      box.replaceChildren(...parts, h("p", { class: "gain-line" }, "All cash. It hasn't bought anything yet, so there's no gain to show."));
      return;
    }
    const today = dayGain(now);
    if (today) parts.push(gainLine(today.gain, today.share, today.date === nyDate(Date.now()) ? `today, ${shortDay(today.date)}` : `on ${shortDay(today.date)}, the last market day`));
    const whole = stretch(now, "all");
    const first = whole?.base.equity ?? saved?.account?.[0]?.equity;
    if (first) parts.push(gainLine(equity - first, equity / first - 1, `in total, since it started on ${shortDay(start)}`));

    const periods = openPeriods(now);
    if (!periods.find((p) => p.key === chosen)?.open) chosen = "all";
    const part = stretch(now, chosen);
    if (part && part.points.length > 1) {
      const span = part.from === part.to ? `${shortDay(part.to)}, one day` : `${shortDay(part.from)} to ${shortDay(part.to)}`;
      const figure = (cls, name, key) =>
        part.base[key] && part.points.at(-1)[key] != null
          ? h("li", {}, h("i", { class: `key key-${cls}` }), h("span", {}, name), " ", h("strong", {}, pct(part.points.at(-1)[key] / part.base[key] - 1, 2)))
          : null;
      const cash = acct?.equity ? acct.cash / acct.equity : 0;
      parts.push(
        growthGraph(part, span),
        h(
          "div",
          { class: "periods", role: "group", "aria-label": "Period shown" },
          periods.map((p) =>
            h(
              "button",
              { type: "button", "aria-pressed": String(p.key === chosen), disabled: !p.open, onclick: () => { chosen = p.key; draw(); box.querySelector('[aria-pressed="true"]').focus(); } },
              p.label,
            ),
          ),
        ),
        h(
          "div",
          { class: "compare" },
          h("p", {}, `Growth, ${span}`),
          h("ul", {}, figure("me", "This account", "equity"), ...FUNDS.map((f) => figure(f.cls, term(f.term, f.name), f.fund))),
        ),
        h(
          "p",
          { class: "small" },
          cash > 0.2 ? `${Math.round(cash * 100)}% of the account is cash, so it moves less than the market. ` : "",
          periods.some((p) => !p.open) ? (part.daily ? "Live prices are off right now, so only daily values show." : "Longer periods open as the account gets older.") : "",
        ),
      );
    } else parts.push(h("p", { class: "small" }, "The graph starts after two days of data."));
    box.replaceChildren(...parts);
  };
  draw();
  box.refresh = draw;
  return box;
}

export const readHistory = (url, desk) => getJSON(`${url}/history?desk=${desk}`).catch(() => null);

// ---------- every idea the agents had ----------

// What became of an idea, in the order a new one meets each hurdle, last first.
export const OUTCOMES = {
  trading: "Trading now",
  waiting: "Waiting for a spot",
  retired: "Traded, then retired",
  reviewer: "Turned down by the code reviewer",
  failed: "Failed the test on past prices",
  copy: "Copied an earlier idea",
  broken: "Broke the rules or crashed",
};

export function outcome(row) {
  if (row.status === "live" || row.status === "probation") return "trading";
  if (row.status === "bench") return "waiting";
  if (row.status === "retired") return "retired";
  if (row.stage === "review") return "reviewer";
  if (row.stage === "bar" || row.stage === "extra_year" || row.stage === "training") return "failed";
  return row.stage === "duplicate" ? "copy" : "broken";
}

// One mark per idea, in a row for each outcome. `href(outcome)` links a row to its ideas.
export function ideaField(rows, href, note = "It has to pass every check to trade.") {
  const n = {};
  for (const r of rows) n[outcome(r)] = (n[outcome(r)] || 0) + 1;
  const trading = n.trading || 0;
  return h(
    "section",
    { class: "field-box", "aria-label": "Every idea so far" },
    h("h2", {}, `${rows.length} ideas, ${trading ? `${trading} trading` : "none passed"}`),
    h("p", { class: "small" }, `Each mark is one idea an AI agent had. ${note}`),
    h(
      "ul",
      { class: "marks" },
      Object.entries(OUTCOMES)
        .filter(([k]) => n[k])
        .map(([k, text]) =>
          h(
            "li",
            { class: `marks-${k}` },
            h(
              href ? "a" : "div",
              { href: href?.(k), class: "marks-line" },
              h("span", { class: "marks-text" }, h("strong", {}, String(n[k])), " ", text),
              h("span", { class: "marks-row", "aria-hidden": "true" }, Array.from({ length: n[k] }, () => h("i"))),
            ),
          ),
        ),
    ),
  );
}
