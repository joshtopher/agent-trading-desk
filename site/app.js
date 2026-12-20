// Agent Trading Desk dashboard. Reads data/strategies.json and data/curves/*.json, which the
// live loop writes after each daily run (trading/live/history.py). No build step, no backend.

const main = document.getElementById("main");
const tip = document.getElementById("tip");
const DATA = "data/strategies.json";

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
  no_edge: "No edge over buy-and-hold",
  too_risky: "Drawdown too deep",
  too_few_trades: "Too few trades to judge",
  sandbox: "Its code crashed",
  unsafe_code: "Its code did something unsafe",
  duplicate: "Same signals as an earlier strategy",
  overused_family: "Its family was tried too often lately",
  rejected: "The code reviewer turned it down",
  bar: "Missed the bar",
  review: "The code reviewer turned it down",
};

let data = null;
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
  const sign = v > 0.05 ? "+" : v < -0.05 ? "−" : "";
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
    return "The code reviewer found no real edge";
  }
  if (row.status === "rejected" && row.stage === "bar" && row.notes?.startsWith("no_edge:")) {
    const detail = row.notes.slice("no_edge:".length).trim();
    return detail.charAt(0).toUpperCase() + detail.slice(1);
  }
  const text = REASON[code] || row.reason || REASON[row.stage] || "";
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

function gainCaption(row) {
  if (row.gain_source === "live") return `since it joined on ${day(row.start)}`;
  if (row.gain_source === "backtest") return "in its held-out backtest";
  return "";
}

async function getJSON(url) {
  const res = await fetch(url, { cache: "no-cache" });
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
      getJSON(`data/curves/${encodeURIComponent(key)}.json`).catch(() => null),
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
    t.textContent = "Live from here";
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
              h("span", { class: "legend-n" }, pct(ser.values.at(-1))),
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
    h("div", { class: "graph-head" }, h("h2", { id: "graph-h" }, "How the roster is doing")),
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
      const lead =
        view === "individual"
          ? "One line per strategy."
          : "The whole roster as one line: each strategy's return weighted by its share of the money today, with cash left out.";
      const source = withBacktest
        ? liveCount
          ? "The dashed part is the held-out backtest, the stretch of history each strategy was tested on but never tuned on. The solid part is live results on real prices."
          : "These are the held-out backtests, the stretch of history each strategy was tested on but never tuned on. Live results join the lines after the first trading day."
        : "Live results on real prices, since each strategy joined the roster.";
      const extra = !withBacktest && liveCount && missing ? ` ${missing} joined too recently to have a line yet.` : "";
      noteEl.textContent = `${lead} ${source}${extra}`;

      if (!series.length) {
        noteEl.textContent = "";
        holder.replaceChildren(
          h(
            "div",
            { class: "graph-empty" },
            h("p", {}, "No live results yet. They start after the roster's first full trading day."),
            h("p", { class: "note" }, "Turn on Show backtest to see how these strategies did in testing."),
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
          multiChart({ series: [{ ...c, liveFrom, name: "Whole roster", color: "#233db8" }], label: "Combined return" }),
        );
      }
      for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.view === view));
      check.checked = withBacktest;
    };
    const buttons = [
      ["individual", "Individual"],
      ["combined", "Combined"],
    ].map(([v, text]) =>
      h("button", { type: "button", class: "seg-btn", "data-view": v, onclick: () => { view = v; draw(); } }, text),
    );
    const check = h("input", { type: "checkbox", onchange: (e) => { withBacktest = e.target.checked; draw(); } });
    section.firstChild.append(
      h(
        "div",
        { class: "graph-controls" },
        h("label", { class: "check" }, check, "Show backtest"),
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
      "The live loop publishes its results here after each weekday run, at 4:30 PM New York time. Check back after the next run.",
    ),
  );
}

function roster() {
  const cap = data.roster_cap || 8;
  const live = data.strategies
    .filter(isOnRoster)
    .sort((a, b) => (b.gain_pct ?? -9) - (a.gain_pct ?? -9) || (b.sleeve_usd ?? 0) - (a.sleeve_usd ?? 0));
  const bench = data.strategies.filter((r) => r.status === "bench");
  const retired = data.strategies
    .filter((r) => r.status === "retired")
    .sort((a, b) => (b.end || "").localeCompare(a.end || ""))
    .slice(0, 6);
  const tried = data.strategies.length;

  const account = data.account || [];
  const equity = account.at(-1)?.equity;
  const since = account.length > 1 ? equity / account[0].equity - 1 : null;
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
        `The strategies trading the paper account right now, ranked by their own return. ${tried} ideas tried so far.`,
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
          class: `seg seg-${tone(r.gain_pct)}${r.status === "probation" ? " seg-probation" : ""}${share < 0.07 ? " seg-narrow" : ""}`,
          style: `flex-grow:${share}`,
        },
        h(
          "a",
          {
            href: `#/s/${encodeURIComponent(r.name)}`,
            "aria-label": `${words(r.name)}: ${usd(r.sleeve_usd)}, ${pct(r.gain_pct)}`,
          },
          h("span", { class: "seg-name" }, words(r.name)),
          h("span", { class: "seg-figs" }, `${usd(r.sleeve_usd)}`),
        ),
      ),
    );
  }
  if (data.reserve_usd) {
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
      h("span", { class: "sw sw-up" }), "Gaining ",
      h("span", { class: "sw sw-down" }), "Losing ",
      h("span", { class: "sw sw-flat" }), "Flat ",
      h("span", { class: "sw sw-reserve" }), "Cash. ",
      "Each strategy starts with an equal slice, then its slice grows or shrinks with its own results, up to 40% of the account.",
    ),
  );

  // Standings
  const body = h("tbody");
  live.forEach((r, i) => {
    body.append(
      h(
        "tr",
        {},
        h("td", { class: "pos" }, String(i + 1)),
        h(
          "th",
          { scope: "row" },
          strategyLink(r),
          h("span", { class: "sub" }, family(r.family), r.status === "probation" ? `, on probation until ${day(r.probation_until)}` : ""),
        ),
        h("td", { class: `n gain t-${tone(r.gain_pct)}` }, pct(r.gain_pct)),
        h("td", { class: "n" }, num(r.sharpe_today)),
        h("td", { class: "n wide" }, usd(r.sleeve_usd)),
        h("td", { class: `n wide t-${tone(r.sleeve_profit_usd)}` }, r.sleeve_profit_usd === null || r.sleeve_profit_usd === undefined ? "—" : `${r.sleeve_profit_usd > 0 ? "+" : ""}${usd(r.sleeve_profit_usd)}`),
        h("td", { class: "wide" }, day(r.start)),
      ),
    );
  });
  for (let i = live.length; i < cap; i++) {
    body.append(
      h(
        "tr",
        { class: "open" },
        h("td", { class: "pos" }, String(i + 1)),
        h(
          "td",
          { colspan: 6 },
          i === live.length
            ? "Open spot. The agents keep proposing strategies until one passes the bar and the code review."
            : "Open spot",
        ),
      ),
    );
  }
  const standings = h(
    "section",
    { class: "standings", "aria-labelledby": "standings-h" },
    h("h2", { id: "standings-h" }, "Standings"),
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
            h("th", { class: "n", scope: "col", title: "The strategy's own percentage return since it joined" }, "Gain"),
            h("th", { class: "n", scope: "col", title: "Held-out Sharpe ratio on today's recheck" }, "Sharpe"),
            h("th", { class: "n wide", scope: "col" }, "Its money"),
            h("th", { class: "n wide", scope: "col" }, "Made or lost"),
            h("th", { class: "wide", scope: "col" }, "Joined"),
          ),
        ),
        body,
      ),
    ),
  );

  const parts = [head, rosterGraph(live), accountBlock, standings];

  if (bench.length) {
    parts.push(
      h(
        "section",
        { class: "aside-list" },
        h("h2", {}, "On the bench"),
        h("p", {}, "Rechecked every day. The best one that still passes comes back when a spot opens."),
        h(
          "ul",
          {},
          bench.map((r) =>
            h("li", {}, strategyLink(r), h("span", { class: "sub" }, `Sharpe today ${num(r.sharpe_today)}, benched ${day(r.end)}`)),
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
    chartSection.append(h("p", { class: "note" }, "The chart starts once the account has two days of history."));
  }
  parts.push(chartSection);

  if (retired.length) {
    parts.push(
      h(
        "section",
        { class: "aside-list" },
        h("h2", {}, "Recently retired"),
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
            "No strategies match these filters. ",
            h("button", { class: "link", type: "button", onclick: () => { Object.assign(state, { status: "all", family: "all", q: "" }); syncControls(); render(); } }, "Clear the filters"),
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
    h("option", { value: "all" }, "All families"),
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
          "Each idea an agent proposed, whether it made the roster or not. Rejected ideas show their held-out backtest return and why they were turned down.",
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
        h("label", { class: "field" }, h("span", {}, "Family"), famSelect),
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
            h("th", { class: "n", scope: "col" }, "Gain"),
            h("th", { class: "n wide", scope: "col", title: "Sharpe ratio in the held-out backtest when it was tested" }, "Tested Sharpe"),
            h("th", { class: "wide", scope: "col" }, "Tested"),
            h("th", { class: "wide", scope: "col" }, "Outcome"),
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
    ["Family", family(row.family)],
    ["Tested", day(row.tested)],
  ];
  if (isOnRoster(row) || row.status === "bench" || (row.status === "retired" && row.start !== row.tested)) {
    facts.push(["On the roster since", day(row.start)]);
  }
  if (row.status === "probation") facts.push(["Probation ends", day(row.probation_until)]);
  if (row.end && row.status !== "rejected") facts.push([row.status === "bench" ? "Benched" : "Left", day(row.end)]);
  facts.push(["Sharpe when tested", num(row.backtest_sharpe)]);
  facts.push(["Return when tested", pct(row.backtest_gain_pct)]);
  if (row.sharpe_today !== undefined && row.sharpe_today !== null) facts.push(["Sharpe today", num(row.sharpe_today)]);
  if (row.sleeve_usd) {
    facts.push(["Its money", usd(row.sleeve_usd)]);
    facts.push(["Share of the account", pct(row.weight, 0).replace("+", "")]);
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
    if (live) charts.append(chartFor(live, "Since joining the roster", "Return of its own signals on real prices, fees included."));
    else if (isOnRoster(row)) {
      charts.append(
        h("section", { class: "chart-block" }, h("h2", {}, "Since joining the roster"), h("p", { class: "note" }, "Its live record starts with its first full trading day on the roster.")),
      );
    }
    if (back) charts.append(chartFor(back, "Held-out backtest", "The most recent stretch of history, which it was never tuned on. This is the test it had to pass."));
    if (!live && !back) charts.append(h("p", { class: "note" }, "No performance curve was saved for this one."));
  });

  const thesis = (row.description || "").split("\n").filter(Boolean);
  const verdict =
    row.status === "rejected" || row.status === "retired"
      ? h(
          "section",
          { class: "verdict" },
          h("h2", {}, row.status === "rejected" ? "Why it was rejected" : "Why it was retired"),
          h("p", { class: "verdict-main" }, reasonText(row) || "No reason was recorded."),
          row.notes && row.stage === "review"
            ? h("blockquote", {}, h("p", {}, row.notes), h("footer", {}, "The code reviewer agent"))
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
        row.gain_pct === null || row.gain_pct === undefined
          ? h("span", { class: "big-cap" }, "No result: it never finished a backtest")
          : [h("span", { class: `big-n t-${tone(row.gain_pct)}` }, pct(row.gain_pct)), h("span", { class: "big-cap" }, gainCaption(row))],
      ),
    ),
    h(
      "div",
      { class: "detail-body" },
      h(
        "div",
        { class: "detail-main" },
        thesis.length ? h("section", { class: "thesis" }, h("h2", {}, "The idea"), thesis.map((p) => h("p", {}, p))) : null,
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
    data = await getJSON(DATA);
    if (!data.strategies || !data.strategies.length) data = null;
  } catch {
    data = null;
  }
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

start();
