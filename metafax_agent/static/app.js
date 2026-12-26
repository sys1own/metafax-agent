"use strict";
/* Workspace shell: projects, composer and plan gating, live telemetry over SSE, inspector tabs and probe. */
(function () {
  const F = window.MetafaxFormat;
  const UI = window.MetafaxInspector;
  const el = UI.el;
  const $ = (id) => document.getElementById(id);

  const MAX_DIRECTIVE = 8000;
  const GROUP_LABEL = {
    CERTIFIED: "CERTIFIED", INFEASIBLE_PROOF: "INFEASIBLE PROOF", CHECKPOINTED: "CHECKPOINTED", AWAITING_APPROVAL: "AWAITING APPROVAL",
    REFUSED: "REFUSED", UNCERTIFIED: "UNCERTIFIED", RUNNING: "RUNNING", DRAFT: "DRAFT",
  };
  const FIELD_IDS = ["directive", "entry-mode", "composer-domain", "base-material", "thermal-ceiling", "tolerance", "tolerance-unit", "budget"];
  const TABS = ["dossier", "spec", "frontier", "pareto", "audit"];
  const CERTIFIED_DESIGN = ["GOAL_ACHIEVED_CERTIFIED", "PARETO_CONVERGED_CERTIFIED"];
  const COMMANDS = ["status", "audit", "dossier", "spec", "log", "pareto", "probe", "export"];

  const state = {
    projects: [], project: null, runId: null, source: null, seen: new Set(), steps: 0, visited: new Set(), activeMode: null,
    plan: null, parent: null, tagMode: "Auto", tab: "dossier", capabilities: null, timer: null, clock: null,
    probe: null, trashed: null, opening: 0, preflightTimer: null,
  };

  class ApiError extends Error {
    constructor(status, body) {
      super((body && body.detail && String(body.detail)) || `request failed (${status})`);
      this.status = status;
      this.code = (body && body.error) || "REQUEST_FAILED";
    }
  }
  async function api(method, path, body) {
    const response = await fetch(path, {
      method, headers: body === undefined ? {} : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const data = await response.json().catch(() => null);
    if (!response.ok) throw new ApiError(response.status, data);
    return data;
  }
  const describe = (err) => (err instanceof ApiError ? `${err.code}: ${F.formatText(err.message)}` : String(err));

  /* ================================================================ server facts */
  async function loadCapabilities() {
    const caps = await api("GET", "/api/v1/capabilities");
    state.capabilities = caps;
    const native = caps.native_runtime;
    $("runtime-pill").setAttribute("data-state", native.ready ? "ready" : "missing");
    $("runtime-text").textContent = native.ready ? `Rust TMM Ready \u00B7 ${native.points}/${native.points}` : "Rust TMM unavailable";
    $("runtime-pill").title = native.ready ? `Rust / Python parity on ${native.points} points, max delta ${F.formatError(native.max_delta)}` : native.detail;
    for (const select of [$("domain-select"), $("composer-domain")]) {
      for (const option of select.options) {
        const domain = caps.domains.find((d) => d.id === option.value);
        if (domain && !domain.available) {
          option.disabled = true;
          option.textContent = `${domain.label} (no data)`;
          option.title = domain.reason;
        }
      }
    }
    if (Number($("budget").value) > caps.max_run_usd) $("budget").value = String(caps.max_run_usd);
    $("budget").max = String(caps.max_run_usd);
    $("budget").title = `server cap ${F.formatUsd(caps.max_run_usd, { kind: "cap" })}`;
    if (!caps.provider.ready) showMessage(caps.provider.detail || "No model key is configured; only zero-cost verdicts can complete.", "info");
  }

  async function loadPacks() {
    const packs = await api("GET", "/api/v1/packs");
    const select = $("base-material");
    const group = (label, values) => {
      const node = el("optgroup", { label });
      node.append(...values.map((v) => el("option", { value: v, text: v })));
      return node;
    };
    select.append(group("Optical substrate", packs.substrates), group("Lattice solid", packs.solids));
  }

  /* ================================================================ projects rail */
  async function loadProjects() {
    state.projects = await api("GET", "/api/v1/projects");
    renderProjects();
  }

  function renderProjects() {
    const query = $("project-search").value.trim().toLowerCase();
    const filter = $("verdict-filter").value;
    const list = $("projects-list");
    list.replaceChildren();
    for (const p of state.projects) {
      if (filter && p.group !== filter) continue;
      if (query && !`${p.name} @project:${p.project_id}`.toLowerCase().includes(query)) continue;
      const active = state.project && state.project.project_id === p.project_id;
      const trash = el("button", { type: "button", class: "trash-btn", title: "Move to trash", "aria-label": `Trash ${p.name}`, text: "\u00D7" });
      const card = el("li", { class: `project-card${active ? " active" : ""}`, tabindex: "0", "data-id": p.project_id },
        el("div", { class: "project-name", text: p.name }),
        el("div", { class: "project-meta", text: `@project:${p.project_id}` }),
        el("div", { class: "project-row" },
          el("span", { class: "verdict-badge", "data-group": p.integrity === "TAMPERED" ? "TAMPERED" : p.group, title: p.status,
            text: p.integrity === "TAMPERED" ? "TAMPERED" : p.status === "FRONTIER_EXHAUSTED_CERTIFIED" ? "EXHAUSTED \u00B7 NO DESIGN" : GROUP_LABEL[p.group] }),
          el("span", { class: "project-meta", text: `${p.cycles} cyc \u00B7 ${F.formatUsd(p.settled_usd + p.aux_usd)}` })),
        trash);
      card.addEventListener("click", () => guard(() => chooseProject(p.project_id)));
      card.addEventListener("keydown", (e) => { if (e.key === "Enter") guard(() => chooseProject(p.project_id)); });
      trash.addEventListener("click", (e) => {
        e.stopPropagation();
        guard(async () => {
          await api("DELETE", `/api/v1/projects/${p.project_id}`);
          state.trashed = p.project_id;
          $("undo-trash-btn").hidden = false;
          $("undo-trash-btn").textContent = `Undo trash of ${p.project_id}`;
          if (active) resetWorkspace();
          await loadProjects();
        });
      });
      list.append(card);
    }
    if (!list.children.length) list.append(el("li", { class: "muted", text: state.projects.length ? "No project matches." : "No projects yet." }));
  }

  async function chooseProject(id) {
    if (state.tagMode === "Ask") {
      const answer = await api("GET", `/api/v1/projects/${id}/summary`);
      commandOutput([`@project:${id}  (ledger read, ${answer.tokens_used} tokens)`, ...answer.lines.map(F.formatText)]);
      return;
    }
    await openProject(id);
    if (state.tagMode === "Iterate") {
      setParent(state.project);
      expandComposer(true);
      $("directive").focus();
    } else if (state.tagMode === "Resume") {
      await resumeRun();
    }
  }

  function setParent(project) {
    state.parent = project ? { id: project.project_id, name: project.name } : null;
    $("parent-pill").hidden = !project;
    if (project) {
      $("parent-id").textContent = `@project:${project.project_id}`;
      $("parent-name").textContent = project.name;
      $("parent-mode").textContent = "ITERATE";
    }
  }

  /* ================================================================ composer and plan */
  function fields() {
    return {
      entry_mode: $("entry-mode").value, domain: $("composer-domain").value, base_material: $("base-material").value,
      thermal_ceiling_k: $("thermal-ceiling").value === "" ? null : Number($("thermal-ceiling").value),
      tolerance_value: $("tolerance").value === "" ? null : Number($("tolerance").value),
      tolerance_unit: $("tolerance-unit").value,
    };
  }
  // Programmatic writes raise no input event, so they never invalidate a reviewed plan by themselves.
  function setFields(values) {
    const v = values || {};
    $("entry-mode").value = v.entry_mode || "target";
    $("composer-domain").value = v.domain || "AUTO";
    $("domain-select").value = v.domain || "AUTO";
    $("base-material").value = v.base_material || "";
    $("thermal-ceiling").value = v.thermal_ceiling_k ?? "";
    $("tolerance").value = v.tolerance_value ?? "";
    $("tolerance-unit").value = v.tolerance_unit || "nm";
  }
  function setDirective(text) {
    $("directive").value = text;
    countDirective();
  }
  function countDirective() {
    const n = $("directive").value.length;
    $("directive-count").textContent = `${n} / ${MAX_DIRECTIVE}`;
  }
  function showMessage(text, kind) {
    const box = $("composer-msg");
    box.hidden = !text;
    box.textContent = text || "";
    box.setAttribute("data-kind", kind || "error");
  }
  function validDirective() {
    const text = $("directive").value.trim();
    if (!text) { showMessage("The task directive is empty."); return null; }
    if (text.length > MAX_DIRECTIVE) { showMessage(`The task directive is longer than ${MAX_DIRECTIVE} characters.`); return null; }
    return text;
  }
  function expandComposer(open) {
    $("composer-body").hidden = !open;
    $("composer-toggle").textContent = open ? "Collapse" : "Expand";
    $("composer-toggle").setAttribute("aria-expanded", String(open));
  }

  function composerEdited() {
    showMessage("");
    markPlanStale();
    clearTimeout(state.preflightTimer);
    state.preflightTimer = setTimeout(() => guard(checkPreflight), 600);
  }
  async function checkPreflight() {
    const directive = $("directive").value.trim();
    if (directive.length < 24 || directive.length > MAX_DIRECTIVE) return;
    const answer = await api("POST", "/api/v1/preflight", { directive, fields: fields() });
    if ($("directive").value.trim() !== directive) return;
    if (!answer.ok) showMessage(`${answer.code}: ${answer.detail} (${F.formatUsd(0)} spent)`, answer.code.startsWith("REFUSED") ? "error" : "info");
  }

  function markPlanStale() {
    const plan = state.plan;
    if (!plan || plan.stale) return;
    plan.stale = true;
    plan.ready = false;
    plan.digest = null;
    $("plan-run-btn").disabled = true;
    $("plan-run-btn").setAttribute("aria-disabled", "true");
    $("plan-apply-btn").disabled = true;
    $("plan-meta").textContent = "Inputs changed — re-plan required";
    $("plan-digest").textContent = "assumptions_digest invalidated";
    if (plan.id) guard(() => api("POST", `/api/v1/plan/${plan.id}/invalidate`, {}));
  }
  function cancelPlan() {
    const stale = state.plan && !state.plan.stale ? state.plan.id : null;
    if (stale) guard(() => api("POST", `/api/v1/plan/${stale}/invalidate`, {}));
    state.plan = null;
    $("plan-card").hidden = true;
  }

  async function passesPreflight(directive) {
    const answer = await api("POST", "/api/v1/preflight", { directive, fields: fields() });
    if (answer.ok) return true;
    showMessage(`${answer.code}: ${answer.detail} (${F.formatUsd(0)} spent)`);
    expandComposer(true);
    return false;
  }

  function collectedAnswers() {
    if (!state.plan || !state.plan.answers) return [];
    return Object.values(state.plan.answers).filter((a) => a && a.answer && a.answer.trim());
  }

  function updateReplanButton() {
    const btn = $("plan-replan-btn");
    const needs = Boolean(state.plan && !state.plan.ready && !state.plan.stale);
    btn.hidden = !needs;
    btn.disabled = !needs || !collectedAnswers().length;
  }

  async function makePlan(options = {}) {
    const directive = validDirective();
    if (!directive) return;
    clearTimeout(state.preflightTimer);
    // a directive the parser cannot read yet may still be planned: only refusals stop here
    const check = await api("POST", "/api/v1/preflight", { directive, fields: fields() });
    if (!check.ok && check.code.startsWith("REFUSED")) { showMessage(`${check.code}: ${check.detail} (${F.formatUsd(0)} spent)`); return; }
    const answers = options.useAnswers !== false ? collectedAnswers() : [];
    const prior = state.plan && !state.plan.ready && !state.plan.stale ? state.plan.prior : null;
    cancelPlan();
    showMessage("");
    const button = $("plan-btn");
    const replan = $("plan-replan-btn");
    button.disabled = true;
    replan.disabled = true;
    button.textContent = "Planning\u2026";
    const snapshot = JSON.stringify([directive, fields(), $("budget").value]);
    try {
      const body = {
        directive, fields: fields(), budget_cap_usd: Number($("budget").value) || null,
        parent_id: state.parent ? state.parent.id : null,
      };
      if (answers.length) body.clarification_answers = answers;
      if (prior) body.prior_plan = prior;
      const plan = await api("POST", "/api/v1/plan", body);
      if (snapshot !== JSON.stringify([$("directive").value.trim(), fields(), $("budget").value])) {
        showMessage("An input changed while planning; the plan was discarded.", "info");
        return;
      }
      renderPlan(plan, directive);
    } finally {
      button.disabled = false;
      button.textContent = "Plan with Flash";
      updateReplanButton();
    }
  }

  function renderPlan(plan, directive) {
    const plannedDirective = plan.proposed_directive || directive;
    const isReady = plan.status === "READY";
    state.plan = {
      id: plan.plan_id, digest: plan.assumptions_digest, directive: plannedDirective, fields: plan.fields,
      budget: plan.budget_cap_usd, ready: isReady, stale: false, answers: {},
      prior: isReady ? null : { problem: plan.problem, restated_goal: plan.restated_goal, clarifications: plan.clarifications },
    };
    $("plan-card").hidden = false;
    $("plan-meta").textContent = `${plan.status} \u00B7 ${plan.planner_model} \u00B7 ${F.formatUsd(plan.planner_cost_usd)} \u00B7 nothing has run`;
    $("plan-goal").textContent = isReady ? (plan.restated_goal || "Plan ready for review.") : plan.problem;
    const showDir = isReady && Boolean(plan.proposed_directive);
    $("plan-directive-wrap").hidden = !showDir;
    $("plan-directive").textContent = showDir ? plan.proposed_directive : "";
    const facts = $("plan-fields");
    facts.replaceChildren();
    if (plan.lock) {
      const lock = plan.lock;
      const targetText = lock.targets.length
        ? lock.targets.map((t) => `${t.name} ${t.comparator} ${F.formatExact(t.threshold)}`).join("; ")
        : (lock.anisotropy_ratio_min ? `k_par / k_perp >= ${F.formatExact(lock.anisotropy_ratio_min)}` : "\u2014");
      const rows = [
        ["Domain", lock.physics_domain],
        ["Targets", targetText],
        ["Band", lock.band ? `${F.formatExact(lock.band[0])}-${F.formatExact(lock.band[1])} ${lock.band[2]}` : "\u2014"],
        ["Tolerance", lock.tol_abs_nm ? `\u00B1${F.formatExact(lock.tol_abs_nm)} nm` : lock.tol_rel ? `\u00B1${F.formatPercent(lock.tol_rel)}` : "\u2014"],
        ["Thermal ceiling", lock.process_t_max_k ? `${F.formatExact(lock.process_t_max_k)} K` : "from materials"],
        ["Budget cap", F.formatUsd(plan.budget_cap_usd, { kind: "cap" })],
      ];
      for (const [k, v] of rows) facts.append(el("div", {}, el("dt", { text: k }), el("dd", { text: v })));
    }
    const chips = $("plan-chips");
    chips.replaceChildren();
    (plan.clarifications || []).forEach((c, idx) => {
      const group = el("div", { class: "clarify", "data-idx": String(idx) }, el("span", { class: "clarify-q", text: c.question }));
      const chipButtons = [];
      const custom = el("input", {
        class: "well-input mono clarify-input", type: "text", placeholder: "Custom answer\u2026",
        "aria-label": `Custom answer for ${c.question}`,
      });
      const selectOption = (value, clickedBtn) => {
        if (!state.plan) return;
        for (const b of chipButtons) {
          const active = b === clickedBtn;
          b.classList.toggle("selected", active);
          b.setAttribute("aria-pressed", String(active));
        }
        if (clickedBtn) custom.value = "";
        if (value && value.trim()) {
          state.plan.answers[idx] = { field: c.field || "directive", question: c.question, answer: value.trim() };
        } else {
          delete state.plan.answers[idx];
        }
        updateReplanButton();
      };
      for (const option of (c.options || [])) {
        const chip = el("button", { type: "button", class: "chip", "aria-pressed": "false", text: option });
        chipButtons.push(chip);
        chip.addEventListener("click", () => {
          const already = chip.classList.contains("selected");
          selectOption(already ? "" : option, already ? null : chip);
        });
        group.append(chip);
      }
      custom.addEventListener("input", () => selectOption(custom.value, null));
      group.append(custom);
      chips.append(group);
    });
    const ledger = $("plan-ledger");
    ledger.replaceChildren(...plan.assumptions_ledger.map((a) => el("li", {}, el("span", { class: "src", text: a.source }), el("span", { text: F.formatText(a.text) }))));
    if (!plan.assumptions_ledger.length) ledger.replaceChildren(el("li", {}, el("span", { class: "src", text: "NONE" }), el("span", { text: isReady ? "No assumption is needed." : "Select answers above, then click Apply Answers & Re-plan." })));
    $("plan-count").textContent = String(plan.assumptions_ledger.length);
    $("plan-run-btn").textContent = plan.assumptions_ledger.length ? "Approve Assumptions & Run" : "Run Planned Task";
    $("plan-run-btn").disabled = !state.plan.ready;
    $("plan-run-btn").setAttribute("aria-disabled", String(!state.plan.ready));
    $("plan-apply-btn").disabled = !state.plan.ready;
    $("plan-digest").textContent = plan.assumptions_digest ? `digest ${plan.assumptions_digest.slice(0, 12)}\u2026` : "";
    updateReplanButton();
    $("plan-card").scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  async function submitRun(extra) {
    const directive = extra.directive || validDirective();
    if (!directive) return;
    showMessage("");
    clearTimeout(state.preflightTimer);
    const draft = state.project && state.project.status === "DRAFT" ? state.project.project_id : null;
    $("run-btn").disabled = true;
    try {
      // a project tag is resolved by the server, which then applies the same checks
      if (!extra.plan_id && !directive.includes("@project:") && !(await passesPreflight(directive))) return;
      const out = await api("POST", "/api/v1/runs", {
        directive, fields: fields(), budget_cap_usd: $("budget").value === "" ? null : Number($("budget").value),
        parent_id: state.parent ? state.parent.id : null, project_id: draft, ...extra,
      });
      cancelPlan();
      setParent(null);
      await loadProjects();
      await openProject(out.project_id);
      const notes = [];
      if (out.applied_fields && out.applied_fields.length) notes.push(`Fields added to the contract: ${out.applied_fields.join("; ")}`);
      if (out.warnings && out.warnings.length) notes.push(...out.warnings.map((w) => `Warning: ${w}`));
      if (notes.length) commandOutput(notes);
    } catch (err) {
      showMessage(err instanceof ApiError && err.status === 422 ? `${describe(err)} (${F.formatUsd(0)} spent)` : describe(err));
      expandComposer(true);
    } finally {
      $("run-btn").disabled = false;
    }
  }

  async function runPlanned() {
    const plan = state.plan;
    if (!plan || plan.stale || !plan.ready) return;
    setDirective(plan.directive);
    setFields(plan.fields);
    $("budget").value = String(plan.budget);
    await submitRun({ directive: plan.directive, fields: plan.fields, budget_cap_usd: plan.budget, plan_id: plan.id, assumptions_digest: plan.digest, assumptions_approved: true });
  }

  /* ================================================================ telemetry deck */
  function setModes(active, running, proof) {
    state.activeMode = active;
    for (const node of $("mode-strip").children) {
      const mode = node.getAttribute("data-mode");
      node.classList.toggle("active", mode === active);
      node.classList.toggle("done", mode !== active && state.visited.has(mode));
      if (mode === active) node.setAttribute("aria-current", "step");
      else node.removeAttribute("aria-current");
    }
    $("mode-strip").setAttribute("data-running", String(running));
    $("mode-strip").setAttribute("data-proof", String(Boolean(proof)));
  }
  // A zero gap reads as closed only when the design behind it was certified; otherwise it says what is missing.
  function gapState(distance, status) {
    if (typeof distance !== "number") return "";
    if (CERTIFIED_DESIGN.includes(status)) return "closed";
    return distance === 0 ? "unsealed" : "open";
  }
  function setGap(distance, status) {
    const known = typeof distance === "number";
    const gap = gapState(distance, status);
    $("gap-value").textContent = known ? F.formatGap(distance) : "\u2014";
    $("gap-value").closest(".gap-gauge").setAttribute("data-gap", gap);
    $("gap-state").textContent = { closed: "closed", unsealed: "not yet certified", open: "not closed" }[gap] || "";
    $("gap-fill").style.width = known ? `${Math.max(0, Math.min(1, 1 - distance)) * 100}%` : "0%";
  }
  function setVerdict(status) {
    const badge = $("hud-verdict");
    badge.textContent = !status || status === "DRAFT" ? "IDLE" : status;
    badge.setAttribute("data-group", UI.verdictGroup(status));
  }
  function setTelemetry(t) {
    if (!t) return;
    setGap(t.d_min, state.project && state.project.running ? "RUNNING" : state.project && state.project.status);
    $("hud-delta").textContent = F.formatMetric(t.progress_total);
    $("hud-cache").textContent = F.formatPercent(t.cache_hit_ratio);
    $("hud-cycle").textContent = String(t.cycle);
    setSpend(t.spent_usd, t.cap_usd);
  }
  function setSpend(spent, cap) {
    $("hud-spend").textContent = `${F.formatUsd(spent)} / ${F.formatUsd(cap, { kind: "cap" })}`;
    const aux = state.project ? state.project.aux_usd : 0;
    $("top-spend").textContent = F.formatUsd((spent || 0) + aux);
  }
  // Elapsed is working time: every finished segment (run, approve, resume) plus the one still going.
  function tick() {
    if (!state.clock) { $("hud-clock").textContent = "--:--"; return; }
    const { done, since } = state.clock;
    const total = done + (since ? Math.max(0, Date.now() / 1000 - since) : 0);
    $("hud-clock").textContent = !since && total < 1 ? "<1s" : F.formatClock(total);
  }
  function clockOf(project) {
    if (!project.runs.length) return null;
    const live = project.running ? project.runs[project.runs.length - 1] : null;
    const done = project.runs.reduce((sum, r) => sum + (r !== live && r.ended_at ? r.ended_at - r.started_at : 0), 0);
    return { done, since: live && live.started_at };
  }
  function setRunning(running, resumable) {
    $("pause-btn").hidden = !running;
    $("stop-btn").hidden = !running;
    $("resume-btn").hidden = running || !resumable;
    $("log-live-dot").hidden = !running;
    clearInterval(state.timer);
    if (running) state.timer = setInterval(tick, 1000);
    tick();
  }
  function showRunError(text) {
    $("run-error").hidden = !text;
    $("run-error").textContent = text || "";
  }

  function addStep(step) {
    const key = `${step.run_id}:${step.id}`;
    if (state.seen.has(key)) return;
    state.seen.add(key);
    const box = $("log-entries");
    if (!state.steps) box.replaceChildren();
    const pinned = box.scrollHeight - box.scrollTop - box.clientHeight < 24;
    const glyph = { ok: "\u2713", witness: "\u25C7", fail: "\u2717", info: "\u00B7" }[step.mark] || "\u00B7";
    box.append(el("div", { class: "log-line", "data-mark": step.mark, "data-key": key },
      el("span", { class: "log-mark", text: glyph }), el("span", { class: "log-stage", text: step.stage }),
      el("span", { class: "log-text", text: F.formatText(step.text) })));
    state.steps += 1;
    $("log-count").textContent = `${state.steps} step${state.steps === 1 ? "" : "s"}`;
    if (pinned) box.scrollTop = box.scrollHeight;
  }
  function resetDeck() {
    closeStream();
    state.seen.clear();
    state.visited.clear();
    state.steps = 0;
    state.clock = null;
    state.runId = null;
    $("log-entries").replaceChildren(el("div", { class: "log-idle", text: "Idle. Run a task to stream verified steps." }));
    $("log-count").textContent = "0 steps";
    setModes(null, false, false);
    setGap(null);
    $("approval-reason").textContent = "";
    for (const id of ["hud-delta", "hud-cache", "hud-spend"]) $(id).textContent = "\u2014";
    $("hud-cycle").textContent = "0";
    $("top-spend").textContent = F.formatUsd(0);
    setVerdict(null);
    showRunError("");
    $("spec-btn").disabled = true;
    for (const card of document.querySelectorAll("[data-export]")) card.disabled = true;
    setRunning(false, false);
    $("approval-card").hidden = true;
  }
  function resetWorkspace() {
    state.project = null;
    history.replaceState(null, "", location.pathname);
    resetDeck();
    setAuditPill("pending");
    commandOutput([]);
    UI.renderDossier(null);
    UI.renderSpec(null);
    UI.renderAudit("pending");
    clearProbe("Probing needs an audit-clean certified design.");
    if (state.tab !== "dossier") selectTab("dossier");
    expandComposer(true);
  }

  function closeStream() {
    if (state.source) state.source.close();
    state.source = null;
  }
  function openStream(runId) {
    closeStream();
    const source = new EventSource(`/api/v1/runs/${runId}/events`);
    state.source = source;
    const on = (type, handler) => source.addEventListener(type, (event) => {
      if (state.source !== source) return;
      const data = JSON.parse(event.data);
      handler(data, Number(event.lastEventId));
    });
    on("step_log", (data, id) => addStep({ ...data, id }));
    on("telemetry", (data) => {
      state.visited.add(data.mode);
      setModes(data.mode, true, false);
      setTelemetry(data);
    });
    on("witness", () => { if (state.tab === "frontier") guard(() => loadTab("frontier")); });
    on("certificate", () => { if (state.tab === "frontier") guard(() => loadTab("frontier")); });
    const finish = () => {
      source.close();
      if (state.source === source) state.source = null;
      const id = state.project && state.project.project_id;
      guard(async () => {
        await loadProjects();
        if (id) await openProject(id, { keepTab: true });
      });
    };
    on("run_completed", finish);
    on("run_failed", (data) => { showRunError(`${data.code}: ${data.detail}`); finish(); });
  }

  async function openProject(id, options = {}) {
    const ticket = (state.opening += 1);
    const project = await api("GET", `/api/v1/projects/${id}`);
    if (ticket !== state.opening) return;
    const same = state.project && state.project.project_id === id;
    state.project = project;
    history.replaceState(null, "", `#${id}`);
    if (!same) {
      resetDeck();
      cancelPlan();
      setParent(null);
      commandOutput([]);
      clearProbe("Probing needs an audit-clean certified design.");
    }
    closeStream();
    setDirective(project.directive);
    setFields(project.fields);
    showMessage("");
    for (const step of project.steps) addStep(step);
    state.runId = project.run_id;
    const run = project.runs[project.runs.length - 1];
    state.clock = clockOf(project);
    const group = UI.verdictGroup(project.status);
    if (run) state.visited.add("SEED_BIDIRECTIONAL");
    if (project.telemetry) { state.visited.add(project.telemetry.mode); setTelemetry(project.telemetry); }
    setSpend(project.settled_usd, project.cap_usd ?? 0);
    setVerdict(project.status);
    showRunError(project.status === "FAILED" ? project.note : "");
    if (project.running) {
      setModes(state.activeMode || (project.telemetry ? project.telemetry.mode : "SEED_BIDIRECTIONAL"), true, false);
      openStream(project.run_id);
    } else if (run && ["CERTIFIED", "INFEASIBLE_PROOF", "UNCERTIFIED", "AWAITING_APPROVAL"].includes(group)) {
      const done = group === "CERTIFIED" || group === "INFEASIBLE_PROOF";
      setModes(done ? "TERMINATE" : (project.telemetry ? project.telemetry.mode : "SEED_BIDIRECTIONAL"), false, group === "INFEASIBLE_PROOF");
    } else if (run) {
      setModes(project.telemetry ? project.telemetry.mode : "SEED_BIDIRECTIONAL", false, false);
    }
    if (run && !project.running) { // the sealed outcome wins over the last streamed event
      setGap(project.d_min, project.status);
      $("hud-delta").textContent = F.formatMetric(project.progress_total);
      $("hud-cycle").textContent = String(project.cycles);
    }
    setRunning(project.running, project.resumable);
    const hasDesign = CERTIFIED_DESIGN.includes(project.status); // an exhausted frontier is proven, but has no design
    $("spec-btn").disabled = !hasDesign;
    for (const card of document.querySelectorAll("[data-export]")) {
      const kind = card.getAttribute("data-export");
      card.disabled = !project.has_dossier || (kind !== "bundle" && !hasDesign);
    }
    renderApproval(project.approval);
    renderRaiseCap(project);
    expandComposer(!run);
    setAuditPill(project.integrity === "TAMPERED" ? "tampered" : "pending");
    if (!options.keepTab && state.tab !== "dossier") selectTab("dossier");
    renderProjects();
    if (run && !project.running) {
      if (project.has_dossier) await runAudit({ quiet: true });
      if (ticket !== state.opening) return;
      const frontier = await api("GET", `/api/v1/projects/${id}/frontier`);
      if (ticket !== state.opening) return;
      for (const entry of frontier.cycle_log) state.visited.add(entry.mode);
      setModes(state.activeMode, false, group === "INFEASIBLE_PROOF");
    }
    await loadTab(state.tab);
  }

  function renderApproval(approval) {
    $("approval-card").hidden = !approval;
    if (!approval) return;
    $("approval-reason").textContent = F.formatText(approval.reason || "");
    const pending = new Set(approval.pending);
    $("approval-list").replaceChildren(...approval.assumptions.map((a) => el("li", { class: pending.has(a) ? "pending" : "" },
      el("span", { class: "src", text: pending.has(a) ? "PENDING" : "LEDGER" }), el("span", { text: F.formatText(a) }))));
    $("approve-run-btn").setAttribute("data-digest", approval.assumptions_digest);
  }
  async function approveRun() {
    await api("POST", `/api/v1/runs/${state.runId}/approve`, { assumptions_digest: $("approve-run-btn").getAttribute("data-digest") });
    await loadProjects();
    await openProject(state.project.project_id);
  }
  async function resumeRun() {
    if (!state.project || !state.project.resumable) {
      showRunError("This project has no checkpoint to resume.");
      return;
    }
    // A plain resume sends no cap, so the server keeps the one this run was authorized with.
    await api("POST", `/api/v1/runs/${state.runId}/resume`, {});
    await loadProjects();
    await openProject(state.project.project_id);
  }
  function renderRaiseCap(project) {
    const stopped = project.status === "BUDGET_EXHAUSTED_CHECKPOINTED" && project.resumable && !project.running;
    $("raise-cap").hidden = !stopped;
    if (!stopped) return;
    $("raise-cap-current").textContent = F.formatUsd(project.cap_usd, { kind: "cap" });
    $("raise-cap-input").value = "";
  }
  async function raiseCap() {
    const cap = Number($("raise-cap-input").value);
    if (!(cap > (state.project.cap_usd || 0))) {
      showRunError(`Enter a cap above ${F.formatUsd(state.project.cap_usd, { kind: "cap" })}.`);
      return;
    }
    await api("POST", `/api/v1/runs/${state.runId}/resume`, { budget_cap_usd: cap, confirm_cap_increase: true });
    await loadProjects();
    await openProject(state.project.project_id);
  }

  /* ================================================================ inspector tabs */
  function setAuditPill(status) {
    const text = { verified: "AUDIT: VERIFIED \u00B7 0x16", intact: "SEAL INTACT \u00B7 NOT CERTIFIED", tampered: "AUDIT: TAMPERED" };
    $("audit-pill").setAttribute("data-state", status);
    $("audit-pill-text").textContent = text[status] || "AUDIT: PENDING";
  }
  async function runAudit(options = {}) {
    const id = state.project && state.project.project_id;
    if (!id) { UI.renderAudit("pending", { detail: "Open a project first." }); return null; }
    try {
      const data = await api("POST", `/api/v1/projects/${id}/audit`, {});
      if (state.project.project_id !== id) return null;
      // an intact seal on a paused or inconclusive run is not a verified design
      const proven = ["CERTIFIED", "INFEASIBLE_PROOF"].includes(UI.verdictGroup(data.verdict));
      setAuditPill(proven ? "verified" : "intact");
      UI.renderAudit("verified", data);
      return data;
    } catch (err) {
      if (state.project.project_id !== id) return null;
      const tampered = err.code === "TAMPERED";
      setAuditPill(tampered ? "tampered" : "pending");
      UI.renderAudit(tampered ? "tampered" : "pending", { detail: describe(err) });
      if (tampered) await loadProjects();
      if (!options.quiet) commandOutput([describe(err)]);
      return null;
    }
  }

  function selectTab(name) {
    state.tab = name;
    for (const tab of document.querySelectorAll(".tab")) {
      const on = tab.getAttribute("data-tab") === name;
      tab.classList.toggle("active", on);
      tab.setAttribute("aria-selected", String(on));
    }
    for (const t of TABS) $(`panel-${t}`).hidden = t !== name;
  }
  async function loadTab(name) {
    const id = state.project && state.project.project_id;
    if (!id) return;
    const current = () => state.project && state.project.project_id === id && state.tab === name;
    if (name === "dossier") {
      const data = state.project.has_dossier ? await api("GET", `/api/v1/projects/${id}/dossier`) : null;
      if (current()) UI.renderDossier(data);
    } else if (name === "spec") {
      const data = await api("GET", `/api/v1/projects/${id}/spec`);
      if (current()) UI.renderSpec(data);
      $("spec-note").textContent = "";
    } else if (name === "frontier") {
      const data = await api("GET", `/api/v1/projects/${id}/frontier`);
      if (current()) UI.renderFrontier(data);
    } else if (name === "pareto") {
      await loadProbe(id);
    }
  }
  async function openTab(name) {
    selectTab(name);
    await loadTab(name);
    $(`panel-${name}`).closest(".inspector").scrollIntoView({ block: "start", behavior: "smooth" });
  }

  async function makeSpec() {
    if (!state.project) return;
    const id = state.project.project_id;
    const button = $("spec-btn");
    button.disabled = true;
    $("spec-note").textContent = "Writing\u2026";
    try {
      const data = await api("POST", `/api/v1/projects/${id}/spec`, { commentary: $("spec-commentary").checked });
      UI.renderSpec(data);
      $("spec-note").textContent = `${data.note ? `${data.note}. ` : ""}commentary cost ${F.formatUsd(data.commentary_cost_usd)}`;
      state.project.aux_usd = data.aux_usd;
      setSpend(state.project.settled_usd, state.project.cap_usd ?? 0);
      await runAudit({ quiet: true });
      await loadProjects();
    } catch (err) {
      $("spec-note").textContent = describe(err);
    } finally {
      button.disabled = false;
    }
  }

  async function download(kind) {
    if (!state.project) return;
    const response = await fetch(`/api/v1/projects/${state.project.project_id}/export/${kind}`);
    if (!response.ok) throw new ApiError(response.status, await response.json().catch(() => null));
    const disposition = response.headers.get("Content-Disposition") || "";
    const name = (disposition.match(/filename="([^"]+)"/) || [])[1] || `${kind}.bin`;
    const url = URL.createObjectURL(await response.blob());
    const link = el("a", { href: url, download: name });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  /* ================================================================ probe */
  function clearProbe(message) {
    state.probe = null;
    $("probe-empty").hidden = false;
    $("probe-empty").textContent = message;
    $("probe-content").hidden = true;
    $("ood-banner").hidden = true;
  }
  const shown = (value) => String(Number(Number(value).toFixed(4)));

  async function loadProbe(id) {
    if (state.probe && state.probe.id === id) return;
    if (!CERTIFIED_DESIGN.includes(state.project.status) || state.project.integrity === "TAMPERED") {
      clearProbe(`Probing needs an audit-clean certified design; this project is ${state.project.status}.`);
      return;
    }
    let base;
    let frontier;
    try {
      [base, frontier] = await Promise.all([api("POST", `/api/v1/projects/${id}/probe`, {}), api("GET", `/api/v1/projects/${id}/frontier`)]);
    } catch (err) {
      if (state.project && state.project.project_id === id) clearProbe(describe(err));
      return;
    }
    if (!state.project || state.project.project_id !== id) return;
    state.probe = { id, domain: base.certified_domain, pareto: frontier.pareto };
    $("probe-empty").hidden = true;
    $("probe-content").hidden = false;
    buildProbeForm(base.certified_domain);
    showProbe(base);
  }

  function buildProbeForm(domain) {
    const host = $("probe-params");
    host.replaceChildren();
    const add = (key, label, value, note) => {
      const input = el("input", { class: "well-input mono", type: "number", step: "any", "data-key": key, "data-shown": shown(value), "aria-label": label });
      input.value = shown(value);
      host.append(el("label", { class: "probe-field" }, el("span", { class: "micro-label", text: label }), input, el("small", { text: note })));
    };
    for (const [name, p] of Object.entries(domain.parameters)) {
      add(`param:${name}`, name, p.value, `certified ${F.formatMetric(p.value, { compact: true })} \u00B1 ${F.formatMetric(p.tolerance, { compact: true })}`);
    }
    if (domain.tol_abs_nm) add("tol_abs_nm", "tolerance \u00B1nm", domain.tol_abs_nm, `certified up to ${F.formatExact(domain.tol_abs_nm)} nm`);
    if (domain.tol_rel) add("tol_rel", "tolerance \u00B1 fraction", domain.tol_rel, `certified up to ${F.formatPercent(domain.tol_rel)}`);
    if (domain.band) {
      add("band_lo", `band low (${domain.band_unit})`, domain.band[0], `certified from ${F.formatExact(domain.band[0])}`);
      add("band_hi", `band high (${domain.band_unit})`, domain.band[1], `certified to ${F.formatExact(domain.band[1])}`);
    }
  }

  function probeRequest() {
    const request = { settings: {} };
    const inputs = [...$("probe-params").querySelectorAll("input")];
    const changed = (input) => input.value !== "" && input.value !== input.getAttribute("data-shown");
    for (const input of inputs) {
      const key = input.getAttribute("data-key");
      if (key.startsWith("param:") && changed(input)) request.settings[key.slice(6)] = Number(input.value);
      if ((key === "tol_abs_nm" || key === "tol_rel") && changed(input)) request[key] = Number(input.value);
    }
    const lo = inputs.find((i) => i.getAttribute("data-key") === "band_lo");
    const hi = inputs.find((i) => i.getAttribute("data-key") === "band_hi");
    if (lo && hi && (changed(lo) || changed(hi))) request.band = [Number(lo.value), Number(hi.value)];
    return request;
  }

  async function runProbe() {
    if (!state.probe) return;
    const { id } = state.probe;
    const request = probeRequest();
    try {
      const result = await api("POST", `/api/v1/projects/${id}/probe`, request);
      if (state.probe && state.probe.id === id) { state.probe.request = request; showProbe(result); }
    } catch (err) {
      $("probe-output").replaceChildren(el("div", { class: "bad", text: describe(err) }));
    }
  }

  function showProbe(result) {
    UI.renderProbeResult(result);
    const primary = result.results[0];
    const onSameAxis = result.curve && primary && (result.curve.y_label === primary.name || /^E\*/.test(result.curve.y_label));
    UI.renderCurve(result.curve, onSameAxis ? primary.threshold : null);
    let active = null;
    if (primary && primary.name === "reflectance" && state.probe.pareto.length) {
      const count = result.parameters.n_pairs || lockedPairs();
      if (count) active = { x: 2 * count, y: primary.certified_bound ?? primary.nominal };
    }
    UI.renderPareto(state.probe.pareto, active, primary && primary.name === "reflectance" ? primary.threshold : null);
    const outside = result.domain_status === "OUT_OF_CERTIFIED_DOMAIN";
    $("ood-banner").hidden = !outside;
    $("ood-reasons").replaceChildren(...result.outside.map((r) => el("li", { text: F.formatText(r) })));
  }
  function lockedPairs() {
    const match = state.project && state.project.directive.match(/\b(\d+)[- ]?(?:pair|period|bilayer)s?\b/i);
    return match ? Number(match[1]) : null;
  }

  async function resetProbe() {
    const id = state.probe && state.probe.id;
    state.probe = null;
    if (id) await loadProbe(id);
  }

  // Rewrites the stated bounds in the directive so the new run is asked for what was probed. Never starts a run.
  function newRunFromProbe() {
    if (!state.probe || !state.project) return;
    const request = state.probe.request || {};
    const project = state.project;
    let text = project.directive;
    const values = { ...project.fields };
    const notes = [];
    const replace = (pattern, phrase, sentence) => {
      text = pattern.test(text) ? text.replace(pattern, phrase) : `${text.replace(/\s+$/, "")} ${sentence}`;
    };
    if (request.band) {
      const unit = state.probe.domain.band_unit;
      const phrase = `${F.formatExact(request.band[0])}-${F.formatExact(request.band[1])} ${unit}`;
      replace(/\d+(?:\.\d+)? ?(?:nm|Hz)? ?(?:-|\u2013|\u2014|to|and) ?\d+(?:\.\d+)? ?(?:nm|Hz|kHz)\b/, phrase, `Band ${phrase}.`);
      notes.push(`band ${phrase}`);
    }
    const tolerance = request.tol_abs_nm !== undefined ? [request.tol_abs_nm, "nm"] : request.tol_rel !== undefined ? [request.tol_rel * 100, "%"] : null;
    if (tolerance) {
      const phrase = `\u00B1${F.formatExact(tolerance[0])}${tolerance[1] === "%" ? "%" : " nm"}`;
      replace(/(?:\u00B1|\+\/-) ?\d+(?:\.\d+)? ?(?:nm\b|%)/, phrase, `Require a ${phrase} tolerance.`);
      values.tolerance_value = Number(F.formatExact(tolerance[0]));
      values.tolerance_unit = tolerance[1];
      notes.push(`tolerance ${phrase}`);
    }
    resetWorkspace();
    renderProjects();
    setDirective(text);
    setFields(values);
    setParent(project);
    const design = Object.keys(request.settings || {});
    const skipped = design.length ? ` ${design.join(", ")} are design choices; the new run searches for them itself.` : "";
    showMessage(`Prefilled from your probe: ${notes.join(", ") || "same bounds"}.${skipped} Review, then run. Nothing has started.`, "info");
    $("composer").scrollIntoView({ block: "start", behavior: "smooth" });
    $("directive").focus();
  }

  /* ================================================================ commands */
  function commandOutput(lines) {
    $("command-output").hidden = !lines.length;
    $("command-output").textContent = lines.join("\n");
  }
  function parseProbeArgs(args) {
    const req = { settings: {}, operators: [] };
    for (const tok of args) {
      const eq = tok.indexOf("=");
      if (eq <= 0 || eq === tok.length - 1) return { error: `Invalid /probe argument '${tok}': use name=value (e.g. n_pairs=6, tol_abs_nm=5, band=1400-1700).` };
      const key = tok.slice(0, eq);
      const val = tok.slice(eq + 1);
      if (key === "band") {
        const m = val.match(/^(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)$/);
        if (!m) return { error: `Invalid /probe band '${val}': use lo-hi (e.g. band=1400-1700).` };
        const lo = Number(m[1]);
        const hi = Number(m[2]);
        if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo <= 0 || lo > hi) return { error: `Invalid /probe band '${val}': lo must be positive and <= hi.` };
        req.band = [lo, hi];
      } else if (key === "operator") {
        req.operators.push(val);
      } else {
        const num = Number(val);
        if (!Number.isFinite(num)) return { error: `Invalid /probe argument '${tok}': '${val}' is not a finite number.` };
        if (key === "tol_abs_nm" || key === "tol_rel") req[key] = num;
        else req.settings[key] = num;
      }
    }
    if (!req.operators.length) delete req.operators;
    return { request: req };
  }

  async function runCommand(raw) {
    const cleaned = raw.trim().replace(/^\//, "");
    if (!cleaned) { commandOutput([]); return; }
    const tokens = cleaned.split(/\s+/);
    const name = tokens[0].toLowerCase();
    const args = tokens.slice(1);
    if (!COMMANDS.includes(name)) { commandOutput([`Unknown command /${name}. Available: ${COMMANDS.map((c) => `/${c}`).join("  ")}`]); return; }
    if (name === "log") {
      setLogOpen(true);
      commandOutput([`/log: ${state.steps} steps in the Processing Log above.`]);
      $("log-entries").scrollTop = $("log-entries").scrollHeight;
      return;
    }
    if (!state.project) { commandOutput([`/${name} needs an open project.`]); return; }
    if (name === "status") {
      const answer = await api("GET", `/api/v1/projects/${state.project.project_id}/summary`);
      commandOutput(answer.lines.map(F.formatText));
    } else if (name === "audit") {
      await openTab("audit");
      const data = await runAudit();
      if (data) commandOutput([`audit clean: ${data.verdict}, ${F.formatUsd(data.settled_usd)} settled`]);
    } else if (name === "export") {
      commandOutput(["Choose a download under Audit & Export."]);
      await openTab("audit");
    } else if (name === "probe" && args.length) {
      const parsed = parseProbeArgs(args);
      if (parsed.error) { commandOutput([parsed.error]); return; }
      await openTab("pareto");
      const result = await api("POST", `/api/v1/projects/${state.project.project_id}/probe`, parsed.request);
      if (state.probe && state.probe.id === state.project.project_id) { state.probe.request = parsed.request; showProbe(result); }
      const lines = [
        `/probe ${args.join(" ")}: ${result.certifies ? "CERTIFIES" : "DOES NOT CERTIFY"} (${result.domain_status}, 0 tokens)`,
        ...result.results.map((r) => `${r.name}: nominal ${F.formatMetric(r.nominal)}, bound ${r.certified_bound === null ? "—" : F.formatMetric(r.certified_bound)} (${r.comparator} ${F.formatExact(r.threshold)})`),
      ];
      if (result.outside && result.outside.length) lines.push(`Outside certified domain: ${result.outside.join("; ")}`);
      commandOutput(lines);
    } else {
      commandOutput([]);
      await openTab(name === "probe" ? "pareto" : name);
    }
  }

  /* ================================================================ wiring */
  function guard(task) {
    Promise.resolve().then(task).catch((err) => {
      console.warn(describe(err));
      commandOutput([describe(err)]);
    });
  }
  function setLogOpen(open) {
    $("log-entries").hidden = !open;
    $("log-toggle").textContent = open ? "Collapse" : "Expand";
    $("log-toggle").setAttribute("aria-expanded", String(open));
  }
  function toggleRail() {
    const collapsed = $("app-layout").classList.toggle("rail-collapsed");
    $("sidebar-toggle").setAttribute("aria-expanded", String(!collapsed));
  }

  function wire() {
    $("sidebar-toggle").addEventListener("click", toggleRail);
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "b") { e.preventDefault(); toggleRail(); }
      if (e.key === "Escape") commandOutput([]);
    });
    $("new-task-btn").addEventListener("click", () => {
      resetWorkspace();
      cancelPlan();
      setParent(null);
      setDirective("");
      setFields({});
      showMessage("");
      renderProjects();
      $("directive").focus();
    });
    $("project-search").addEventListener("input", renderProjects);
    $("verdict-filter").addEventListener("change", renderProjects);
    for (const button of $("tag-modes").querySelectorAll("button")) {
      button.addEventListener("click", () => {
        state.tagMode = button.getAttribute("data-mode");
        for (const other of $("tag-modes").querySelectorAll("button")) {
          other.classList.toggle("active", other === button);
          other.setAttribute("aria-pressed", String(other === button));
        }
      });
    }
    $("undo-trash-btn").addEventListener("click", () => guard(async () => {
      await api("POST", `/api/v1/projects/${state.trashed}/restore`, {});
      $("undo-trash-btn").hidden = true;
      await loadProjects();
    }));

    for (const id of FIELD_IDS) {
      const node = $(id);
      node.addEventListener("input", composerEdited);
      node.addEventListener("change", composerEdited);
    }
    $("directive").addEventListener("input", countDirective);
    $("composer-domain").addEventListener("change", () => { $("domain-select").value = $("composer-domain").value; });
    $("domain-select").addEventListener("change", () => { $("composer-domain").value = $("domain-select").value; composerEdited(); });
    $("composer-toggle").addEventListener("click", () => expandComposer($("composer-body").hidden));
    $("parent-clear").addEventListener("click", () => { setParent(null); composerEdited(); });
    $("run-btn").addEventListener("click", () => guard(() => submitRun({})));
    $("plan-btn").addEventListener("click", () => guard(async () => {
      try { await makePlan(); } catch (err) { showMessage(describe(err)); }
    }));
    $("plan-replan-btn").addEventListener("click", () => guard(async () => {
      try { await makePlan({ useAnswers: true }); } catch (err) { showMessage(describe(err)); }
    }));
    $("plan-apply-btn").addEventListener("click", () => {
      if (!state.plan || state.plan.stale || !state.plan.ready) return;
      setDirective(state.plan.directive);
      setFields(state.plan.fields);
      $("budget").value = String(state.plan.budget);
      showMessage("Plan applied to the inputs. Nothing has run.", "info");
      expandComposer(true);
    });
    $("plan-run-btn").addEventListener("click", () => guard(runPlanned));
    $("plan-cancel-btn").addEventListener("click", cancelPlan);

    $("pause-btn").addEventListener("click", () => guard(() => api("POST", `/api/v1/runs/${state.runId}/pause`, {})));
    $("stop-btn").addEventListener("click", () => guard(() => api("POST", `/api/v1/runs/${state.runId}/stop`, {})));
    $("resume-btn").addEventListener("click", () => guard(async () => {
      try { await resumeRun(); } catch (err) { showRunError(describe(err)); }
    }));
    $("raise-cap-btn").addEventListener("click", () => guard(async () => {
      try { await raiseCap(); } catch (err) { showRunError(describe(err)); }
    }));
    $("approve-run-btn").addEventListener("click", () => guard(async () => {
      try { await approveRun(); } catch (err) { showRunError(describe(err)); }
    }));
    $("log-toggle").addEventListener("click", () => setLogOpen($("log-entries").hidden));

    for (const tab of document.querySelectorAll(".tab")) tab.addEventListener("click", () => guard(async () => {
      selectTab(tab.getAttribute("data-tab"));
      await loadTab(state.tab);
    }));
    $("spec-btn").addEventListener("click", () => guard(makeSpec));
    $("audit-btn").addEventListener("click", () => guard(() => runAudit()));
    for (const card of document.querySelectorAll("[data-export]")) card.addEventListener("click", () => guard(() => download(card.getAttribute("data-export"))));
    $("probe-btn").addEventListener("click", () => guard(runProbe));
    $("probe-form").addEventListener("submit", (e) => { e.preventDefault(); guard(runProbe); });
    $("ood-reset-btn").addEventListener("click", () => guard(resetProbe));
    $("ood-newrun-btn").addEventListener("click", newRunFromProbe);
    $("command-input").addEventListener("keydown", (e) => {
      if (e.key !== "Enter") return;
      const value = e.target.value;
      e.target.value = "";
      guard(() => runCommand(value));
    });
  }

  async function boot() {
    wire();
    countDirective();
    await Promise.all([loadCapabilities(), loadPacks(), loadProjects()]);
    const id = location.hash.slice(1);
    if (/^p-[0-9a-f]{8}$/.test(id) && state.projects.some((p) => p.project_id === id)) await openProject(id);
  }
  guard(boot);
})();
