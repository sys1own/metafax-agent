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
from metafax_agent.storage.sealing import SealTag, seal_jcs

PLAN_ID_RE = re.compile(r"^pl-[0-9a-f]{12}$")
MAX_ITEMS = 8
SYSTEM = (
    "You prepare a verification run for a metamaterial or microfabrication task. You run nothing and certify nothing. "
    "Return one JSON object: {\"restated_goal\": string, \"assumptions\": [string], "
    "\"clarifications\": [{\"field\": string, \"question\": string, \"options\": [string]}], "
    "\"suggested\": {\"base_material\": string|null, \"thermal_ceiling_k\": number|null, "
    "\"tolerance_value\": number|null, \"tolerance_unit\": \"nm\"|\"%\"|null}}. "
    "List under assumptions every physical premise or value you rely on that the user did not state. "
    "Never change a stated requirement. Suggest a value only when the user left it open and the task needs it. "
    "clarification field is one of: directive, base_material, thermal_ceiling_k, tolerance_value. "
    "At most 6 assumptions and 3 clarifications, each under 160 characters."
)


def _clean(value: Any, limit: int = 200) -> str:
    return " ".join(str(value).split())[:limit]


def digest_of(directive: str, fields: dict[str, Any], budget: float, ledger: list[dict[str, str]]) -> str:
    return seal_jcs(SealTag.CHECKPOINT_STATE, {
        "directive": directive, "fields": fields, "budget_cap_usd": budget,
        "ledger": [[item["source"], item["text"]] for item in ledger]})


class PlanService:
    def __init__(self, config: ServerConfig, meter: SideMeter) -> None:
        self.config, self.meter = config, meter
        self.root = config.projects_dir / ".plans"
        self._lock = threading.RLock()

    def _lock_summary(self, lock) -> dict[str, Any]:
        return {
            "physics_domain": lock.physics_domain,
            "targets": [{"name": t.name, "comparator": t.comparator, "threshold": t.threshold} for t in lock.targets],
            "band": None if lock.band_lo is None else [lock.band_lo, lock.band_hi, lock.band_unit],
            "tol_abs_nm": lock.tol_abs_nm, "tol_rel": lock.tol_rel, "process_t_max_k": lock.process_t_max_k,
            "substrate": lock.substrate, "architecture": lock.named_architecture,
        }

    def _ask_model(self, directive: str, fields: dict[str, Any], summary: dict[str, Any] | None,
                   problem: str) -> tuple[dict[str, Any], float, str]:
        if self.config.provider != "deepseek":
            return {}, 0.0, "scripted (no model was called)"
        user = json.dumps({
            "directive": directive, "user_fields": fields, "parsed_contract": summary, "parse_problem": problem or None,
            "optical_substrates": SUBSTRATES}, ensure_ascii=False)
        content, cost, model = self.meter.ask(SYSTEM, user, label="plan", max_tokens=900)
        try:
            data = json.loads(content)
            if not isinstance(data, dict):
                raise ValueError("not an object")
        except ValueError as exc:
            raise ServiceError(502, "PLANNER_BAD_OUTPUT", f"the planner did not return usable JSON ({exc}); "
                               f"the call cost ${cost:.4f}") from exc
        return data, cost, model

    def plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        directive = validate_directive(payload.get("directive"))
        fields = normalize_fields(payload.get("fields"))
        budget = float(payload.get("budget_cap_usd") or self.config.max_run_usd)
        budget = min(max(budget, 0.0), self.config.max_run_usd)
        screen_scope(directive)  # out-of-scope requests are refused here, before anything is spent
        packs = DataPacks(self.config.packs_dir)
        composed, problem = None, ""
        try:
            composed = compose(directive, fields, packs)
        except PreflightRefusalError:
            raise
        except ConfigError as exc:
            problem = str(exc)
        summary = None if composed is None else self._lock_summary(composed.lock)
        data, cost, model = self._ask_model(directive, fields, summary, problem)
        clarifications = [
            {"field": _clean(c.get("field"), 40), "question": _clean(c.get("question")),
             "options": [_clean(o, 80) for o in (c.get("options") or [])][:4]}
            for c in (data.get("clarifications") or [])[:MAX_ITEMS] if isinstance(c, dict)]
        base = {"planner_cost_usd": cost, "planner_model": model, "executed": False,
                "restated_goal": _clean(data.get("restated_goal", ""), 300)}
        if composed is None:
            return {**base, "status": "NEEDS_CLARIFICATION", "problem": problem, "clarifications": clarifications,
                    "plan_id": None, "assumptions_digest": None, "assumptions_ledger": []}
        ledger: list[dict[str, str]] = []
        proposed = dict(fields)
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
                attempt = compose(directive, trial, packs)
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
        plan_id = f"pl-{uuid.uuid4().hex[:12]}"
        digest = digest_of(directive, proposed, budget, ledger)
        stored = {"plan_id": plan_id, "directive": directive, "fields": proposed, "budget_cap_usd": budget,
                  "ledger": ledger, "digest": digest, "valid": True}
        with self._lock:
            self._save(stored)
        return {**base, "status": "READY", "plan_id": plan_id, "fields": proposed, "budget_cap_usd": budget,
                "lock": self._lock_summary(composed.lock), "clarifications": clarifications,
                "assumptions_ledger": ledger, "assumptions_digest": digest}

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
               digest: str | None) -> list[str]:
        """The approved data-pack priors, or 400 (no digest) or 409 (anything differs)."""
        plan = self._load(plan_id)
        if plan["ledger"] and not digest:
            raise ServiceError(400, "ASSUMPTIONS_DIGEST_REQUIRED",
                               "this plan carries assumptions; approving them requires its assumptions_digest")
        if not plan["valid"]:
            raise ServiceError(409, "ASSUMPTIONS_DIGEST_MISMATCH", "the plan was invalidated by an edit; plan again")
        expected = digest_of(directive, fields, budget, plan["ledger"])
        if expected != plan["digest"] or (plan["ledger"] and digest != plan["digest"]):
            raise ServiceError(409, "ASSUMPTIONS_DIGEST_MISMATCH",
                               "the directive, a field or the ledger differs from what was planned; plan again")
        return [item["text"] for item in plan["ledger"] if item["source"] == "DATA_PACK"]
