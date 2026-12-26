"""Plan with Flash: proposes inputs and lists every assumption. It never starts, seeds into a workspace or certifies.

The ledger the user approves is bound by a BLAKE3 digest to the exact directive and composer fields. Any edit,
or a changed ledger, makes the digest useless.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from typing import Any

from metafax_agent.control.compose import SUBSTRATES, compose, normalize_fields, validate_directive
from metafax_agent.control.live_pipeline import preview_assumptions
from metafax_agent.control.preflight_scope import screen_scope
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.schemas.errors import ConfigError, PreflightRefusalError
from metafax_agent.service.config import ServerConfig
from metafax_agent.service.errors import ServiceError
from metafax_agent.service.meter import SideMeter
from metafax_agent.service.project_service import ProjectStore
from metafax_agent.storage.sealing import SealTag, seal_jcs
from metafax_agent.storage.state_db import StateDB

PLAN_ID_RE = re.compile(r"^pl-[0-9a-f]{12}$")
_TAG = re.compile(r"@project:([A-Za-z0-9-]+)")
MAX_ITEMS = 8


def split_tags(text: str) -> tuple[str, str | None]:
    tags = sorted(set(_TAG.findall(text)))
    if len(tags) > 1:
        raise ServiceError(400, "BAD_REQUEST", "use one @project:<id> tag per request")
    return " ".join(_TAG.sub("", text).split()) if tags else text, tags[0] if tags else None
SYSTEM = (
    "You prepare a formal verification run for a metamaterial or microfabrication task. You run nothing and certify nothing. "
    "The verifier ONLY certifies deterministic worst-case interval bounds across the full band and tolerance box at normal "
    "incidence for passive structures. Never suggest or ask about unsupported modes like 'Band average', 'Mean reflectance', "
    "'Statistical 3-sigma', or 'Monte Carlo'; instead state deterministic worst-case band/tolerance evaluation in assumptions. "
    "Supported domains: OPTICAL, ACOUSTIC, MECHANICAL, THERMAL. Optical substrates: fused_silica, silicon. "
    "Canonical target syntax: 'reflectance >= 0.95', 'reflectance R <= 0.02', 'transmittance >= 0.98', "
    "'absorption >= 0.85', 'E* >= 0.08 E_s', 'E* >= 8.5 GPa', 'k_par >= 50', 'k_perp <= 1', 'k_par / k_perp >= 50'. "
    "Return one JSON object: {\"restated_goal\": string, \"proposed_directive\": string|null, \"assumptions\": [string], "
    "\"clarifications\": [{\"field\": string, \"question\": string, \"options\": [string]}], "
    "\"suggested\": {\"base_material\": string|null, \"thermal_ceiling_k\": number|null, "
    "\"tolerance_value\": number|null, \"tolerance_unit\": \"nm\"|\"%\"|null}}. "
    "When parsed_contract is already present and parse_problem is null, keep proposed_directive null (unless clarification_answers "
    "were given) and return empty clarifications unless a genuine physical ambiguity remains; record scoping defaults in assumptions. "
    "When parse_problem is non-null and clarification_answers is empty, ask 1-3 targeted questions with concrete numeric, "
    "parser-compatible options (e.g. 'R <= 0.02', 'R <= 0.01', 'R <= 0.05' or '1200-1600 nm'). "
    "When clarification_answers is non-empty, synthesize a complete canonical proposed_directive incorporating every user answer "
    "using the exact canonical target syntax above, and list every filled-in default or premise in assumptions. "
    "Never change a stated requirement. clarification field is one of: directive, base_material, thermal_ceiling_k, tolerance_value. "
    "At most 6 assumptions and 3 clarifications, each under 160 characters."
)
_UNSUPPORTED_CHIP_RE = re.compile(
    r"\b(?:band[- ]?average|average(?:d)?(?: across)?|mean reflectance|rms|3[- ]?sigma|three[- ]?sigma|"
    r"statistical|monte[- ]?carlo|probabilistic|gaussian)\b",
    re.I,
)


def _clean(value: Any, limit: int = 200) -> str:
    return " ".join(str(value).split())[:limit]


def _normalize_answers(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, str]] = []
    for item in raw[:MAX_ITEMS]:
        if not isinstance(item, dict):
            continue
        ans = _clean(item.get("answer", ""), 160)
        if not ans:
            continue
        out.append({
            "field": _clean(item.get("field", "directive"), 40) or "directive",
            "question": _clean(item.get("question", ""), 160),
            "answer": ans,
        })
    return out


def _filter_clarifications(raw: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for c in (raw or [])[:MAX_ITEMS]:
        if not isinstance(c, dict):
            continue
        question = _clean(c.get("question", ""))
        if not question or _UNSUPPORTED_CHIP_RE.search(question):
            continue
        options = [_clean(o, 80) for o in (c.get("options") or [])
                   if str(o).strip() and not _UNSUPPORTED_CHIP_RE.search(str(o))][:4]
        field = _clean(c.get("field", "directive"), 40) or "directive"
        if field not in ("directive", "base_material", "thermal_ceiling_k", "tolerance_value"):
            field = "directive"
        out.append({"field": field, "question": question, "options": options})
    return out[:3]


def _fallback_clarifications(directive: str, problem: str) -> list[dict[str, Any]]:
    lowered_prob = problem.lower()
    lowered_dir = directive.lower()
    out: list[dict[str, Any]] = []
    if "no target property" in lowered_prob:
        if any(w in lowered_dir for w in ("antireflection", "anti-reflection", "low-reflection", "low reflection", "ar ")):
            out.append({
                "field": "directive",
                "question": "What worst-case maximum reflectance should the coating certify?",
                "options": ["reflectance R <= 0.02", "reflectance R <= 0.01", "reflectance R <= 0.05"],
            })
        elif any(w in lowered_dir for w in ("acoustic", "sound", "absorber")):
            out.append({
                "field": "directive",
                "question": "What worst-case minimum absorption should be certified?",
                "options": ["absorption >= 0.85", "absorption >= 0.90", "absorption >= 0.80"],
            })
        elif any(w in lowered_dir for w in ("lattice", "truss", "gyroid", "octet", "stiffness", "modulus")):
            out.append({
                "field": "directive",
                "question": "What minimum effective modulus should be certified?",
                "options": ["E* >= 0.08 E_s", "E* >= 0.10 E_s", "E* >= 5 GPa"],
            })
        elif any(w in lowered_dir for w in ("thermal", "laminate", "conductivity")):
            out.append({
                "field": "directive",
                "question": "What thermal conductivity target should be certified?",
                "options": ["k_par / k_perp >= 50", "k_par >= 50", "k_perp <= 1.0"],
            })
        else:
            out.append({
                "field": "directive",
                "question": "What numeric target bound should be certified?",
                "options": ["reflectance >= 0.95", "reflectance R <= 0.02", "transmittance >= 0.98"],
            })
    if "wavelength or frequency band" in lowered_prob:
        if any(w in lowered_dir for w in ("acoustic", "sound")):
            out.append({
                "field": "directive",
                "question": "Which frequency band should be verified (worst-case across the band)?",
                "options": ["500-1500 Hz", "800-1200 Hz", "1000-2000 Hz"],
            })
        else:
            out.append({
                "field": "directive",
                "question": "Which wavelength band should be verified (worst-case across the band)?",
                "options": ["1200-1600 nm", "1450-1650 nm", "400-700 nm"],
            })
    return out[:3]


def _apply_answers_to_draft(directive: str, fields: dict[str, Any], answers: list[dict[str, str]]) -> tuple[str, dict[str, Any]]:
    """Deterministically merge structured and directive-level clarification answers into a draft."""
    merged_fields = dict(fields)
    directive_clauses: list[str] = []
    for item in answers:
        field, ans = item["field"], item["answer"]
        if field == "base_material" and not merged_fields.get("base_material"):
            merged_fields["base_material"] = ans
        elif field == "thermal_ceiling_k" and merged_fields.get("thermal_ceiling_k") is None:
            m = re.search(r"\d+(?:\.\d+)?", ans)
            if m:
                merged_fields["thermal_ceiling_k"] = float(m.group(0))
            else:
                directive_clauses.append(ans)
        elif field == "tolerance_value" and merged_fields.get("tolerance_value") is None:
            m = re.search(r"(\d+(?:\.\d+)?)\s*(nm|%)?", ans, re.I)
            if m:
                merged_fields["tolerance_value"] = float(m.group(1))
                if m.group(2) in ("nm", "%"):
                    merged_fields["tolerance_unit"] = m.group(2)
            else:
                directive_clauses.append(ans)
        else:
            if ans.lower() not in directive.lower():
                directive_clauses.append(ans)
    merged_directive = directive
    if directive_clauses:
        base = directive.rstrip(" .;")
        merged_directive = f"{base}, {', '.join(directive_clauses)}."
    return merged_directive, normalize_fields(merged_fields)


def digest_of(directive: str, fields: dict[str, Any], budget: float, ledger: list[dict[str, str]],
              parent_id: str | None = None) -> str:
    payload: dict[str, Any] = {
        "directive": directive, "fields": fields, "budget_cap_usd": budget,
        "ledger": [[item["source"], item["text"]] for item in ledger],
    }
    if parent_id:
        payload["parent_id"] = parent_id
    return seal_jcs(SealTag.CHECKPOINT_STATE, payload)


class PlanService:
    def __init__(self, config: ServerConfig, meter: SideMeter, store: ProjectStore | None = None) -> None:
        self.config, self.meter, self.store = config, meter, store
        self.root = config.projects_dir / ".plans"
        self._lock = threading.RLock()

    def _lock_summary(self, lock) -> dict[str, Any]:
        return {
            "physics_domain": lock.physics_domain,
            "targets": [{"name": t.name, "comparator": t.comparator, "threshold": t.threshold} for t in lock.targets],
            "band": None if lock.band_lo is None else [lock.band_lo, lock.band_hi, lock.band_unit],
            "tol_abs_nm": lock.tol_abs_nm, "tol_rel": lock.tol_rel, "process_t_max_k": lock.process_t_max_k,
            "substrate": lock.substrate, "architecture": lock.named_architecture,
            "anisotropy_ratio_min": lock.anisotropy_ratio_min,
        }

    def _ask_model(
        self, directive: str, fields: dict[str, Any], summary: dict[str, Any] | None, problem: str,
        answers: list[dict[str, str]] | None = None, prior_plan: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], float, str]:
        if self.config.provider != "deepseek":
            return {}, 0.0, "scripted (no model was called)"
        request_body: dict[str, Any] = {
            "directive": directive, "user_fields": fields, "parsed_contract": summary, "parse_problem": problem or None,
            "optical_substrates": SUBSTRATES,
            "verification_semantics": "deterministic worst-case interval bounds across the full band and tolerance box (normal incidence)",
        }
        if answers:
            request_body["clarification_answers"] = answers
        if prior_plan:
            request_body["prior_plan"] = prior_plan
        user = json.dumps(request_body, ensure_ascii=False)
        content, cost, model = self.meter.ask(SYSTEM, user, label="plan", max_tokens=900)
        try:
            data = json.loads(content)
            if not isinstance(data, dict):
                raise ValueError("not an object")
        except ValueError as exc:
            raise ServiceError(502, "PLANNER_BAD_OUTPUT", f"the planner did not return usable JSON ({exc}); "
                               f"the call cost ${cost:.4f}") from exc
        return data, cost, model

    def _parent_warnings(self, parent_id: str, child_lock: Any) -> list[str]:
        if self.store is None or not self.store.has_state(parent_id):
            return []
        try:
            with StateDB(self.store.workspace(parent_id) / "state.db", read_only=True) as db:
                run = db.get_metadata("run")
        except Exception:
            return []
        if not run or not run.get("init_lock"):
            return []
        from metafax_agent.schemas.metair import InitLock
        parent_lock = InitLock.model_validate(run["init_lock"])
        warnings: list[str] = []
        if parent_lock.physics_domain != child_lock.physics_domain:
            warnings.append(
                f"Parent @project:{parent_id} is {parent_lock.physics_domain}, but this directive is "
                f"{child_lock.physics_domain}; parent refutations were not inherited.")
            return warnings
        if parent_lock.substrate != child_lock.substrate:
            warnings.append(
                f"Directive changes substrate from parent's {parent_lock.substrate} to {child_lock.substrate}.")
        parent_targets = {t.name for t in parent_lock.targets}
        child_targets = {t.name for t in child_lock.targets}
        if parent_targets != child_targets:
            warnings.append(
                f"Directive targets {sorted(child_targets)} differ from parent's {sorted(parent_targets)}.")
        return warnings

    def plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_text, tagged = split_tags(str(payload.get("directive") or ""))
        parent = payload.get("parent_id") or tagged
        if parent:
            parent = str(parent)
            if self.store is not None:
                parent_meta = self.store.read(parent)
                raw_text = raw_text.strip() or parent_meta["directive"]
        directive = validate_directive(raw_text)
        fields = normalize_fields(payload.get("fields"))
        answers = _normalize_answers(payload.get("clarification_answers"))
        prior_plan = payload.get("prior_plan") if isinstance(payload.get("prior_plan"), dict) else None
        budget = float(payload.get("budget_cap_usd") or self.config.max_run_usd)
        budget = min(max(budget, 0.0), self.config.max_run_usd)
        screen_scope(directive)  # out-of-scope requests are refused here, before anything is spent
        packs = DataPacks(self.config.packs_dir)

        working_directive, working_fields = (
            _apply_answers_to_draft(directive, fields, answers) if answers else (directive, fields)
        )
        composed, problem = None, ""
        try:
            composed = compose(working_directive, working_fields, packs)
        except PreflightRefusalError:
            raise
        except ConfigError as exc:
            problem = str(exc)
        summary = None if composed is None else self._lock_summary(composed.lock)
        data, cost, model = self._ask_model(directive, working_fields, summary, problem, answers=answers, prior_plan=prior_plan)

        # If Flash proposed a canonicalized directive (e.g. after clarification answers), validate it via the same compose() path.
        final_directive = working_directive
        proposed = dict(working_fields)
        raw_proposed = _clean(data.get("proposed_directive") or "", 4000) if data.get("proposed_directive") else ""
        if raw_proposed and (composed is None or answers):
            try:
                cand_directive = validate_directive(raw_proposed)
                screen_scope(cand_directive)
                cand_composed = compose(cand_directive, proposed, packs)
            except (ConfigError, PreflightRefusalError):
                cand_composed = None
            if cand_composed is not None:
                final_directive, composed, problem = cand_directive, cand_composed, ""

        clarifications = _filter_clarifications(data.get("clarifications"))
        if composed is None and not clarifications:
            clarifications = _fallback_clarifications(working_directive, problem)
        base = {"planner_cost_usd": cost, "planner_model": model, "executed": False,
                "restated_goal": _clean(data.get("restated_goal", ""), 300)}
        if composed is None:
            return {**base, "status": "NEEDS_CLARIFICATION", "problem": problem, "clarifications": clarifications,
                    "plan_id": None, "assumptions_digest": None, "assumptions_ledger": [], "parent_id": parent,
                    "proposed_directive": None, "fields": proposed, "proposed_fields": proposed, "warnings": []}

        ledger: list[dict[str, str]] = []
        for item in answers:
            ledger.append({"source": "CLARIFICATION", "text": f"Applied user answer ({item['field']}): {item['answer']}"})
        suggested = data.get("suggested") if isinstance(data.get("suggested"), dict) else {}
        for key in ("base_material", "thermal_ceiling_k", "tolerance_value"):
            value = suggested.get(key)
            if value in (None, "") or proposed.get(key) not in (None, ""):
                continue
            trial = {**proposed, key: value}
            if key == "tolerance_value" and suggested.get("tolerance_unit") in ("nm", "%"):
                trial["tolerance_unit"] = suggested["tolerance_unit"]
            try:  # a suggestion that conflicts with the directive is dropped, not forced
                trial = normalize_fields(trial)
                attempt = compose(final_directive, trial, packs)
            except (ConfigError, PreflightRefusalError):
                continue
            if attempt.lock.seal() == composed.lock.seal():
                continue
            proposed, composed = trial, attempt
            unit = f" {trial['tolerance_unit']}" if key == "tolerance_value" else ""
            ledger.append({"source": "PLANNER", "text": f"Adds a requirement you did not state: {key} = {value}{unit}"})
        ledger += [{"source": "PLANNER", "text": _clean(a)} for a in (data.get("assumptions") or [])[:MAX_ITEMS]
                   if str(a).strip()]
        ledger += [{"source": "DEFAULT", "text": f"Parser default: {d}"} for d in composed.lock.defaults_applied]
        ledger += [{"source": "DATA_PACK", "text": a} for a in preview_assumptions(composed.lock, packs)]
        warnings = self._parent_warnings(parent, composed.lock) if parent else []
        plan_id = f"pl-{uuid.uuid4().hex[:12]}"
        digest = digest_of(final_directive, proposed, budget, ledger, parent_id=parent)
        stored = {"plan_id": plan_id, "directive": final_directive, "parent_id": parent, "fields": proposed,
                  "budget_cap_usd": budget, "ledger": ledger, "digest": digest, "valid": True}
        with self._lock:
            self._save(stored)
        return {**base, "status": "READY", "plan_id": plan_id, "proposed_directive": final_directive,
                "fields": proposed, "proposed_fields": proposed, "budget_cap_usd": budget,
                "lock": self._lock_summary(composed.lock), "clarifications": clarifications,
                "assumptions_ledger": ledger, "assumptions_digest": digest, "parent_id": parent, "warnings": warnings}

    def _save(self, plan: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f".{plan['plan_id']}.tmp"
        tmp.write_text(json.dumps(plan), encoding="utf-8")
        os.replace(tmp, self.root / f"{plan['plan_id']}.json")

    def _load(self, plan_id: str) -> dict[str, Any]:
        path = self.root / f"{plan_id}.json"
        if not PLAN_ID_RE.match(plan_id or "") or not path.is_file():
            raise ServiceError(409, "ASSUMPTIONS_DIGEST_MISMATCH", "that plan no longer exists; plan again")
        return json.loads(path.read_text(encoding="utf-8"))

    def invalidate(self, plan_id: str) -> None:
        with self._lock:
            plan = self._load(plan_id)
            plan["valid"] = False
            self._save(plan)

    def verify(self, plan_id: str, directive: str, fields: dict[str, Any], budget: float,
               digest: str | None, parent_id: str | None = None) -> list[str]:
        """The approved data-pack priors, or 400 (no digest) or 409 (anything differs)."""
        plan = self._load(plan_id)
        if plan["ledger"] and not digest:
            raise ServiceError(400, "ASSUMPTIONS_DIGEST_REQUIRED",
                               "this plan carries assumptions; approving them requires its assumptions_digest")
        if not plan["valid"]:
            raise ServiceError(409, "ASSUMPTIONS_DIGEST_MISMATCH", "the plan was invalidated by an edit; plan again")
        expected = digest_of(directive, fields, budget, plan["ledger"], parent_id=parent_id)
        if expected != plan["digest"] or (plan["ledger"] and digest != plan["digest"]):
            raise ServiceError(409, "ASSUMPTIONS_DIGEST_MISMATCH",
                               "the directive, a field or the ledger differs from what was planned; plan again")
        return [item["text"] for item in plan["ledger"] if item["source"] == "DATA_PACK"]
