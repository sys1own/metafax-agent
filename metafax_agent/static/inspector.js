"use strict";
/* Evidence inspector: the five tabs. Every node is built with DOM calls; model or ledger text only reaches
   innerHTML through renderMarkdown, which escapes raw HTML first. */
(function () {
  const F = window.MetafaxFormat;
  const SVG = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);

  function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (value === undefined || value === null) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else node.setAttribute(key, value);
    }
    node.append(...children.filter((c) => c !== null && c !== undefined));
    return node;
  }
  function svg(tag, attrs = {}, text) {
    const node = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  }
  const clear = (node) => node.replaceChildren();
  const shortHash = (h) => (h ? `${String(h).slice(0, 16)}\u2026` : "");

  function verdictGroup(status) {
    if (/^(GOAL_ACHIEVED|PARETO_CONVERGED|FRONTIER_EXHAUSTED)_CERTIFIED$/.test(status)) return "CERTIFIED";
    if (status === "DEFINITIVE_INFEASIBILITY_CERTIFIED" || status === "VERIFIED_FALSIFICATION") return "INFEASIBLE_PROOF";
    if (/^(BUDGET_EXHAUSTED_CHECKPOINTED|PAUSED_BY_OPERATOR|STOPPED_BY_OPERATOR|INTERRUPTED)$/.test(status)) return "CHECKPOINTED";
    if (status === "PAUSED_AWAITING_ASSUMPTION_APPROVAL") return "AWAITING_APPROVAL";
    if (String(status).startsWith("REFUSED")) return "REFUSED";
    if (status === "QUEUED" || status === "RUNNING") return "RUNNING";
    if (!status || status === "DRAFT") return "DRAFT";
    return "UNCERTIFIED";
  }

  /* ---------------------------------------------------------------- markdown with math */
  const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  let renderer = null;
  function markdownRenderer() {
    if (renderer) return renderer;
    renderer = new window.marked.Renderer();
    renderer.html = (html) => escapeHtml(typeof html === "string" ? html : html.text);
    renderer.image = (token, _title, text) => escapeHtml(typeof token === "object" && token !== null ? (token.text || "") : (text || ""));
    renderer.link = (token, _title, text) => escapeHtml(typeof token === "object" && token !== null ? (token.text || token.href || "") : (text || ""));
    return renderer;
  }
  // \( \), \[ \] and $$ $$ outside code; a single $ stays a dollar sign because the reports quote USD.
  function renderMarkdown(target, source) {
    const math = [];
    const parts = String(source || "").split(/(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]*`)/);
    const protectedText = parts.map((part, i) => {
      if (i % 2) return part;
      return part.replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)/g, (_m, a, b, c) => {
        math.push({ tex: a ?? b ?? c, display: c === undefined });
        return `\u27E6M${math.length - 1}\u27E7`;
      });
    }).join("");
    target.innerHTML = window.marked.parse(protectedText, { renderer: markdownRenderer(), mangle: false, headerIds: false });
    if (!math.length) return;
    const walker = document.createTreeWalker(target, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) if (walker.currentNode.nodeValue.includes("\u27E6M")) nodes.push(walker.currentNode);
    for (const node of nodes) {
      const pieces = node.nodeValue.split(/\u27E6M(\d+)\u27E7/).map((piece, i) => {
        if (i % 2 === 0) return document.createTextNode(piece);
        const span = el("span");
        const item = math[Number(piece)];
        window.katex.render(item.tex, span, { displayMode: item.display, throwOnError: false, strict: "ignore" });
        return span;
      });
      node.replaceWith(...pieces);
    }
  }

  /* ---------------------------------------------------------------- dossier */
  const SYMBOLS = {
    reflectance: "R", transmittance: "T", absorption: "A", e_star_gpa: "E^{*}", e_rel: "E^{*}/E_{s}",
    k_par: "k_{\\parallel}", k_perp: "k_{\\perp}",
  };
  const symbol = (name) => SYMBOLS[name] || `\\mathrm{${String(name).replace(/_/g, "\\_")}}`;
  const relation = (c) => (c === "<=" ? "\\le" : "\\ge");
  const number = (x) => F.formatMetric(x, { compact: true });

  function claimTex(data) {
    const lock = data.lock || {};
    const unit = lock.band_unit === "Hz" ? "Hz" : "nm";
    const symbolX = unit === "Hz" ? "f" : "\\lambda";
    if (data.certified && data.certified.results.length) {
      const scope = [];
      if (lock.band_lo !== null && lock.band_lo !== undefined) scope.push(`${symbolX} \\in [${F.formatExact(lock.band_lo)},\\,${F.formatExact(lock.band_hi ?? lock.band_lo)}]\\,\\mathrm{${unit}}`);
      if (lock.tol_abs_nm) scope.push(`|\\delta d_i| \\le ${F.formatExact(lock.tol_abs_nm)}\\,\\mathrm{nm}`);
      if (lock.tol_rel) scope.push(`|\\delta p/p| \\le ${F.formatExact(lock.tol_rel * 100)}\\%`);
      const lines = data.certified.results.map((r) => {
        const bound = r.certified_bound ?? r.nominal;
        const extreme = r.comparator === "<=" ? "\\max" : "\\min";
        const lhs = scope.length ? `${extreme}_{${scope.join(",\\;")}} ${symbol(r.name)}` : symbol(r.name);
        return `${lhs} \\;=\\; ${number(bound)} \\;${relation(r.comparator)}\\; ${F.formatExact(r.threshold)}`;
      });
      return { tex: lines.join(" \\\\ "), proof: false };
    }
    const bound = (data.certificates || []).find((c) => c.cert_kind === "PhysicalBoundViolation");
    if (bound && data.verdict === "DEFINITIVE_INFEASIBILITY_CERTIFIED") {
      const unitTex = bound.unit && /^[A-Za-z]+$/.test(bound.unit) ? `\\,\\mathrm{${bound.unit}}` : "";
      const rel = bound.bound_value < bound.requested_value ? "<" : ">";
      return { tex: `\\text{bound} = ${number(bound.bound_value)}${unitTex} \\;${rel}\\; ${F.formatExact(bound.requested_value)}${unitTex} = \\text{requested}`, proof: true };
    }
    return null;
  }

  function renderDag(steps) {
    const strip = $("dag-strip");
    clear(strip);
    $("dag-wrap").hidden = !steps.length;
    for (const s of steps) {
      const line = (label, value) => el("div", { class: "dag-line" }, el("span", { text: label }), el("b", { text: value }));
      const tolerance = s.feature_tol_nm ? `\u00B1${F.formatLength(s.feature_tol_nm)}`
        : s.thickness_tol_rel ? `\u00B1${F.formatPercent(s.thickness_tol_rel)}` : s.thickness_tol_nm ? `\u00B1${F.formatLength(s.thickness_tol_nm)}` : "\u2014";
      const card = el("li", { class: "dag-step", title: `${s.number}. ${s.step_id} on ${s.target}` },
        el("div", { class: "dag-op", text: `${s.number} \u00B7 ${s.operator_id}` }),
        line("T_dep", `${F.formatExact(s.t_process_k)} K`),
        line("T_ceil", s.surviving_t_ceiling_k === null ? "\u2014" : `${F.formatExact(s.surviving_t_ceiling_k)} K`),
        s.thickness_nm !== null ? line("layer", F.formatLength(s.thickness_nm)) : s.d_min_nm ? line("d_min", F.formatLength(s.d_min_nm)) : line("target", s.target),
        line("tol", tolerance));
      strip.append(card);
    }
  }

  /* Why a finished run certified nothing: shown above everything else so it cannot read as an empty result. */
  function renderDiagnosis(diagnosis, verdict) {
    const banner = $("diagnosis-banner");
    banner.hidden = !diagnosis;
    if (!diagnosis) return;
    banner.setAttribute("data-proof", String(verdictGroup(verdict) === "INFEASIBLE_PROOF"));
    const rows = diagnosis.families.map((f) => el("li", {},
      el("span", { class: "mono", text: `${f.family_id} ${f.status} d=${F.formatGap(f.distance)}` }),
      el("span", { text: ` \u2014 ${F.formatText(f.reasons.join(" "))}` }),
      (f.undecided || []).length ? el("span", { text: ` Undecided: ${F.formatText(f.undecided.join(" "))}` }) : null));
    banner.replaceChildren(el("strong", { text: F.formatText(diagnosis.summary) }), el("ul", {}, ...rows));
  }

  function renderDossier(data) {
    $("dossier-empty").hidden = Boolean(data);
    $("dossier-content").hidden = !data;
    if (!data) return;
    renderDiagnosis(data.diagnosis, data.verdict);
    $("seal-header").setAttribute("data-state", data.seal_matches ? "sealed" : "broken");
    $("seal-label").textContent = data.seal_matches ? "[SEALED \u00B7 BLAKE3 0x16]" : "[SEAL MISMATCH \u00B7 BLAKE3 0x16]";
    $("seal-digest").textContent = shortHash(data.seal);
    $("seal-digest").title = data.seal;
    $("seal-verdict").textContent = data.verdict || "UNKNOWN";
    $("seal-verdict").setAttribute("data-group", verdictGroup(data.verdict));
    const claim = data.seal_matches ? claimTex(data) : null;
    $("claim-box").hidden = !claim;
    if (claim) {
      $("claim-box").setAttribute("data-proof", String(claim.proof));
      window.katex.render(`\\begin{gathered} ${claim.tex} \\end{gathered}`, $("claim-math"), { displayMode: true, throwOnError: false, strict: "ignore" });
    }
    renderDag(data.process || []);
    renderMarkdown($("dossier-body"), data.markdown.replace(/^<!--[\s\S]*?-->\s*/, ""));
  }

  /* ---------------------------------------------------------------- spec */
  function renderSpec(data) {
    renderMarkdown($("spec-body"), data && data.exists ? data.markdown : "_No PROCESS_SPEC.md yet. Generate one after a run is certified._");
  }

  /* ---------------------------------------------------------------- frontier */
  const CERT_NUMBERS = {
    PhysicalBoundViolation: (c) => {
      const unit = c.unit && c.unit !== "1" ? ` ${c.unit}` : ""; // "1" marks a dimensionless ratio
      return [["bound", `${number(c.bound_value)}${unit}`], ["requested", `${F.formatExact(c.requested_value)}${unit}`]];
    },
    ThermalBudgetConflictIIS: (c) => [["T required", `${F.formatExact(c.t_required_k)} K`], ["T ceiling", `${F.formatExact(c.t_ceiling_k)} K`], ["material", c.limited_material]],
    FeatureEnvelopeViolation: (c) => [["required", number(c.required)], ["achievable", number(c.achievable)], ["operator", c.operator_id]],
    ToleranceCollapseWitness: (c) => [["threshold", number(c.threshold)], ["counterexample", number(c.counterexample_value)], ["at", number(c.at_wavelength)]],
    ChemicalIncompatibilityWitness: (c) => [["etchant", c.etchant], ["exposed", c.exposed_material], ["operator", c.operator_id]],
    RegimeValidityWitness: (c) => [["ratio", number(c.ratio)], ["limit", number(c.limit)]],
    MultiRootEnclosureWitness: (c) => [["branches", (c.branches || []).map(number).join(", ")]],
  };

  function certCard(c) {
    const card = el("div", { class: "wcard cert", "data-kind": c.cert_kind, "data-scope": c.causal_scope },
      el("h4", {}, el("span", { text: c.cert_kind }), el("span", { class: "muted", text: c.family_id })),
      el("div", { class: "micro-label", text: c.causal_scope }),
      el("p", { text: F.formatText(c.causal_brief) }));
    const grid = el("div", { class: "sens" });
    for (const [label, value] of (CERT_NUMBERS[c.cert_kind] || (() => []))(c)) grid.append(el("span", { text: label }), el("span"), el("span", { text: value }));
    card.append(grid, el("div", { class: "mono muted", title: c.cert_blake3, text: shortHash(c.cert_blake3) }));
    return card;
  }

  const PROCESS_AXES = /^(thermal|feature|overhang|tolerance|aspect)_/;

  function witnessCard(entry) {
    const w = entry.witness;
    const card = el("div", { class: "wcard witness" },
      el("h4", {}, el("span", { text: w.primary_gap_type }), el("span", { class: "muted", text: `cycle ${entry.cycle} \u00B7 ${entry.family_id} \u00B7 d=${F.formatGap(w.total_distance)}` })),
      el("p", { text: F.formatText(w.causal_brief) }));
    if (w.sensitivities.length) {
      const grid = el("div", { class: "sens" });
      let margin = null;
      for (const s of w.sensitivities) {
        const unit = s.unit && s.unit !== "1" ? ` ${s.unit}` : "";
        // process conflicts carry required/achievable; physics entries carry a design value and the property margin
        const process = PROCESS_AXES.test(s.parameter_symbol);
        if (!process && margin === null) margin = s;
        grid.append(el("span", { text: s.parameter_symbol }),
          el("span", { text: process ? `needs ${number(s.current_value)}, limit ${number(s.required_threshold)}${unit}` : `at ${number(s.current_value)}${unit}` }),
          el("span", { title: "local gradient", text: `\u2202 ${F.formatError(s.local_gradient)}` }));
      }
      card.append(grid);
      if (margin) card.append(el("div", { class: "sens-note", text: `property margin ${number(margin.signed_deficit)} against threshold ${F.formatExact(margin.required_threshold)}` }));
    }
    for (const lever of w.bridge_levers) {
      card.append(el("p", {}, el("span", { class: "micro-label", text: lever.lever_kind }), el("br"),
        el("span", { class: "mono", text: lever.allow_listed_candidates.join(", ") || "\u2014" })));
    }
    return card;
  }

  function renderFrontier(data) {
    const body = $("carto-body");
    clear(body);
    for (const row of data.cartography) {
      body.append(el("tr", {},
        el("td", { class: "fam" }, document.createTextNode(row.family_id), el("span", { text: row.label })),
        el("td", {}, el("span", { class: "verdict-badge", "data-group": row.status === "CERTIFIED" ? "CERTIFIED" : "DRAFT", text: row.status })),
        el("td", { class: "num", text: `${row.forward_depth} / ${row.reverse_steps ?? "\u2014"}` }),
        el("td", { class: "num", text: F.formatGap(row.distance) }),
        el("td", { class: "mono", text: row.open_wall || "\u2014" }),
        el("td", { class: "num", text: String(row.elites) })));
    }
    if (!data.cartography.length) body.append(el("tr", {}, el("td", { colspan: "6", class: "muted", text: "No families explored yet." })));
    const fill = (id, items, make, empty) => {
      clear($(id));
      $(id).append(...(items.length ? items.map(make) : [el("div", { class: "muted", text: empty })]));
    };
    fill("witness-cards", [...data.witnesses].reverse(), witnessCard, "No frontier gap witness was emitted.");
    fill("cert-cards", data.certificates, certCard, "No refutation certificate was issued.");
    const cycles = Object.entries(data.billing.by_cycle || {}).sort((a, b) => Number(a[0]) - Number(b[0]));
    fill("billing-rows", cycles.length ? [...cycles, ["total", data.billing.total_usd]] : [],
      ([cycle, usd]) => el("span", { text: `${cycle === "total" ? "total" : `cycle ${cycle}`}  ${F.formatUsd(usd)}` }), "No model call was billed.");
    renderMarkdown($("progress-body"), data.progress_log || "_Empty._");
  }

  /* ---------------------------------------------------------------- charts */
  // Ticks on round multiples, so a label is exactly the value its grid line sits at.
  function niceTicks([lo, hi]) {
    const raw = (hi - lo) / 4 || 1;
    const power = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw * 0.999);
    const values = [];
    for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-9; k += 1) values.push(k * step);
    return { step, values };
  }
  function axes(chart, box, xRange, yRange, xLabel, yLabel) {
    const { left, right, top, bottom } = box;
    const sx = (v) => left + ((v - xRange[0]) / (xRange[1] - xRange[0] || 1)) * (right - left);
    const sy = (v) => bottom - ((v - yRange[0]) / (yRange[1] - yRange[0] || 1)) * (bottom - top);
    const yTicks = niceTicks(yRange);
    for (const y of yTicks.values) {
      chart.append(svg("line", { class: "grid-line", x1: left, x2: right, y1: sy(y), y2: sy(y) }),
        svg("text", { class: "tick", x: left - 6, y: sy(y) + 3, "text-anchor": "end" }, F.formatTick(y, yTicks.step)));
    }
    const xTicks = niceTicks(xRange);
    for (const x of xTicks.values) chart.append(svg("text", { class: "tick", x: sx(x), y: bottom + 14, "text-anchor": "middle" }, F.formatTick(x, xTicks.step)));
    chart.append(svg("line", { class: "axis", x1: left, x2: right, y1: bottom, y2: bottom }),
      svg("line", { class: "axis", x1: left, x2: left, y1: top, y2: bottom }),
      svg("text", { class: "tick", x: right, y: bottom + 28, "text-anchor": "end" }, xLabel),
      svg("text", { class: "tick", x: left, y: top - 8 }, yLabel));
    return { sx, sy };
  }

  function span(values, padding = 0.06) {
    let lo = Math.min(...values);
    let hi = Math.max(...values);
    if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
    const pad = (hi - lo) * padding;
    return [lo - pad, hi + pad];
  }

  function renderPareto(points, active, threshold) {
    const chart = $("pareto-chart");
    const tip = $("chart-tip");
    clear(chart);
    tip.hidden = true;
    chart.parentNode.hidden = !points.length;
    if (!points.length) {
      $("pareto-title").textContent = "Pareto frontier: a sweep is computed for Bragg stacks only";
      return;
    }
    const certified = points.every((p) => p.certified);
    const valueOf = (p) => (certified ? p.worst_value : p.worst_reflectance);
    const axisY = certified && points[0].property !== "reflectance" ? points[0].property : "worst-case R";
    $("pareto-title").textContent = certified
      ? `Pareto frontier: ${points.length} certified designs, ${axisY} against process steps`
      : "Nominal sweep (not certified): worst-case R against process steps";
    const xs = points.map((p) => p.steps);
    const ys = points.map(valueOf).concat(active ? [active.y] : [], threshold ? [threshold] : []);
    const scale = axes(chart, { left: 48, right: 548, top: 24, bottom: 222 }, [Math.min(...xs) - 1, Math.max(...xs) + 1], span(ys), "process steps", axisY);
    if (threshold) chart.append(svg("line", { class: "threshold", x1: 48, x2: 548, y1: scale.sy(threshold), y2: scale.sy(threshold) }));
    const dot = (p, cls, r, label) => {
      const circle = svg("circle", { class: cls, cx: scale.sx(p.x), cy: scale.sy(p.y), r, tabindex: "0" });
      circle.append(svg("title", {}, label));
      const show = () => {
        tip.textContent = label;
        tip.hidden = false;
        const box = chart.getBoundingClientRect();
        const x = (scale.sx(p.x) / 560) * box.width;
        tip.style.left = `${Math.max(4, Math.min(x + 10, box.width - tip.offsetWidth - 4))}px`;
        tip.style.top = `${Math.max(2, (scale.sy(p.y) / 260) * box.height - 26)}px`;
      };
      circle.addEventListener("mouseenter", show);
      circle.addEventListener("focus", show);
      circle.addEventListener("mouseleave", () => { tip.hidden = true; });
      circle.addEventListener("blur", () => { tip.hidden = true; });
      chart.append(circle);
    };
    for (const p of [...points].sort((a, b) => Number(b.dominated) - Number(a.dominated))) {
      const design = certified
        ? `certified ${p.family_id}, ${p.n_pairs ? `${p.n_pairs} pairs, ` : ""}${p.tool}, ${p.property} ${F.formatMetric(p.worst_value)}, size ${F.formatMetric(p.size)} ${p.size_unit}`
        : `${p.n_pairs} pairs, ${p.tool}, R ${F.formatMetric(p.worst_reflectance)}`;
      dot({ x: p.steps, y: valueOf(p) }, p.dominated ? "pt-dom" : "pt-front", p.dominated ? 3 : 4.5,
        `${design}, ${F.formatExact(p.t_peak_k)} K`);
    }
    if (active) dot(active, "pt-active", 5.5, `probed design, R ${F.formatMetric(active.y)}`);
  }

  function renderCurve(curve, threshold) {
    const chart = $("curve-chart");
    clear(chart);
    if (!curve) {
      chart.append(svg("text", { class: "chart-note", x: 280, y: 110, "text-anchor": "middle" }, "This design has no swept variable to plot."));
      $("curve-title").textContent = "Nominal and affine interval";
      return;
    }
    $("curve-title").textContent = curve.bound_label ? `${curve.y_label}: nominal and ${curve.bound_label}`
      : `${curve.y_label}: nominal and ${curve.interval_kind || "nominal sweep"}`;
    const all = curve.nominal.concat(curve.lo, curve.hi).filter((v) => v !== null);
    if (threshold) all.push(threshold);
    const x = curve.x.length > 1 ? [curve.x[0], curve.x[curve.x.length - 1]] : [curve.x[0] - 1, curve.x[0] + 1];
    const scale = axes(chart, { left: 48, right: 548, top: 22, bottom: 184 }, x, span(all), curve.x_label, curve.y_label);
    const path = (values) => values.map((v, i) => (v === null ? null : `${scale.sx(curve.x[i])},${scale.sy(v)}`)).filter(Boolean);
    const low = path(curve.lo);
    const high = path(curve.hi);
    if (low.length && high.length) chart.append(svg("polygon", { class: "interval", points: high.concat(low.reverse()).join(" ") }));
    else if (high.length) chart.append(svg("polyline", { class: "bound", points: high.join(" ") }));
    if (threshold) chart.append(svg("line", { class: "threshold", x1: 48, x2: 548, y1: scale.sy(threshold), y2: scale.sy(threshold) }));
    chart.append(svg("polyline", { class: "curve", points: path(curve.nominal).join(" ") }));
    if (curve.x.length === 1) chart.append(svg("circle", { class: "pt-front", cx: scale.sx(curve.x[0]), cy: scale.sy(curve.nominal[0]), r: 4 }));
  }

  function renderProbeResult(result) {
    const out = $("probe-output");
    clear(out);
    const line = (text, cls) => out.append(el("div", { class: cls, text }));
    line(result.certifies ? "certifies at these settings" : "does NOT certify at these settings", result.certifies ? "ok" : "bad");
    for (const r of result.results) {
      line(`${r.name}  nominal ${F.formatMetric(r.nominal)}  ${r.certified_bound === null || r.certified_bound === undefined ? "no certified interval bound" : `interval bound ${F.formatMetric(r.certified_bound)}`}  (${r.comparator} ${F.formatExact(r.threshold)})`);
    }
    line(`process ${result.process.status}, T_peak ${F.formatExact(result.process.t_peak_k)} K`);
    for (const c of result.process.conflicts) line(`${c.name}: requires ${F.formatMetric(c.required)}, achievable ${F.formatMetric(c.achievable)}`, "bad");
    if (result.curve && "passive" in result.curve) {
      line(`passivity |R|\u00B2 + |T|\u00B2 (power sum) max ${F.formatMetric(result.curve.max_power_sum)} <= 1: ${result.curve.passive ? "holds" : "VIOLATED"}`, result.curve.passive ? "ok" : "bad");
    }
    if (result.reason) line(F.formatText(result.reason));
    line("0 tokens used; nothing was written", "muted");
  }

  function renderAudit(state, data) {
    const banner = $("audit-banner");
    banner.setAttribute("data-state", state);
    const facts = $("audit-facts");
    clear(facts);
    if (state === "verified") {
      banner.textContent = `metafax audit passed: ${data.verdict} is intact.`;
      const rows = [["Dossier seal 0x16", shortHash(data.dossier_seal) || "verified"], ["Seal tags", data.seal_tags],
        ["FROZEN_CORE.lock", data.frozen_core], ["Billing hash chain", data.billing_chain],
        ["Rust / Python parity", `${data.parity_points} points, max delta ${F.formatError(data.parity_max_delta)}`],
        ["Verdict", data.verdict], ["Billed model calls", data.settled_entries], ["Settled spend", F.formatUsd(data.settled_usd)]];
      for (const [k, v] of rows) facts.append(el("div", {}, el("dt", { text: k }), el("dd", { text: String(v) })));
    } else {
      banner.textContent = (data && data.detail) || "Audit has not been run for this project.";
    }
  }

  window.MetafaxInspector = {
    el, verdictGroup, renderMarkdown, renderDossier, renderSpec, renderFrontier, renderPareto, renderCurve, renderProbeResult, renderAudit,
  };
})();
