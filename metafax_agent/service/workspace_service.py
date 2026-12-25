"""The one facade the web layer calls. Every rule about starting, planning and linking projects lives here."""

from __future__ import annotations

from typing import Any

from metafax_agent.control.compose import compose, normalize_fields, validate_directive
from metafax_agent.control.live_pipeline import minimum_gap
from metafax_agent.control.preflight_scope import screen_scope
from metafax_agent.docs_writer.synthesis_dossier import DOSSIER_NAME, STATE_DB_NAME
from metafax_agent.schemas.errors import ConfigError, PreflightRefusalError
from metafax_agent.schemas.metair import InitLock
from metafax_agent.service.config import ServerConfig
from metafax_agent.service.errors import ServiceError
from metafax_agent.service.evidence import Evidence
from metafax_agent.service.meter import SideMeter
from metafax_agent.service.plan_service import PlanService, split_tags
from metafax_agent.service.probe_service import ProbeService
from metafax_agent.service.project_service import RESUMABLE, ProjectStore, verdict_group
from metafax_agent.service.run_manager import RunManager
from metafax_agent.service.sse_v2 import EventBroker
from metafax_agent.storage.state_db import StateDB

MAX_STEPS = 300


class WorkspaceService:
    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.store = ProjectStore(config.projects_dir)
        self.broker = EventBroker(config.projects_dir / ".server" / "events.db")
        self.meter = SideMeter(config)
        self.runs = RunManager(self.store, config, self.broker)
        self.evidence = Evidence(config, self.store, self.meter)
        self.plans = PlanService(config, self.meter, self.store)
        self.probes = ProbeService(config, self.store, self.evidence)

    # ------------------------------------------------------------------ projects
    def create_project(self, payload: dict[str, Any]) -> dict[str, Any]:
        directive = validate_directive(payload.get("directive"))
        screen_scope(directive)
        parent = payload.get("parent_id") or None
        if parent:
            self.store.read(parent)
        return self.store.create(name=str(payload.get("name") or ""), directive=directive,
                                 fields=normalize_fields(payload.get("fields")), parent_id=parent)

    def project(self, project_id: str) -> dict[str, Any]:
        meta = self.store.reconcile(self.store.read(project_id))
        run_ids = [r["run_id"] for r in meta["runs"]]
        steps = [{"run_id": e.run_id, "id": e.event_id, "type": e.event_type, **e.data}
                 for run_id in run_ids for e in self.broker.replay_since(run_id) if e.event_type == "step_log"]
        latest = run_ids[-1] if run_ids else None
        run = self.runs.get(latest) if latest else None
        running = bool(latest and self.runs.is_alive(latest))
        record = None if running else self.store.outcome(project_id)[0]
        if record:  # the sealed outcome, not the last telemetry event, is what the display must agree with
            gap, progress = minimum_gap(record["branches"]), record["progress_total"]
        else:
            live = meta.get("telemetry") or {}
            gap, progress = live.get("d_min"), live.get("progress_total")
        return {
            **meta, "group": verdict_group(meta["status"]), "steps": steps[-MAX_STEPS:], "run_id": latest,
            "has_dossier": (self.store.workspace(project_id) / DOSSIER_NAME).is_file(),
            "running": running, "d_min": gap, "progress_total": progress,
            "approval": run["approval"] if run else None,
            "resumable": meta["status"] in RESUMABLE and self.store.has_state(project_id),
        }

    def summary(self, project_id: str) -> dict[str, Any]:
        """The zero-token answer to Ask: what the ledger already says."""
        meta = self.store.reconcile(self.store.read(project_id))
        record, _ = self.store.outcome(project_id)
        lines = [f"Status: {meta['status']}; {meta['cycles']} probe cycle(s); ${meta['settled_usd']:.4f} settled."]
        if record:
            for r in (record["certified"] or {}).get("results", []):
                bound = r["certified_bound"] if r["certified_bound"] is not None else r["nominal"]
                lines.append(f"Certified {r['name']} {bound:.4f} against {r['comparator']} {r['threshold']:g}.")
            lines += [f"{c['cert_kind']}: {c['causal_brief']}" for c in record["certificates"][:4]]
            if diagnosis := record.get("diagnosis"):
                lines.append(diagnosis["summary"])
            lines.append(f"{len(record['assumptions'])} empirical assumptions are on the ledger.")
        return {"project_id": project_id, "tokens_used": 0, "lines": lines}

    def _inherit_parent(self, parent_id: str, child_lock: InitLock) -> tuple[list[dict[str, Any]], list[str]]:
        """Compare child lock to parent's sealed INIT_LOCK and collect compatible parent MEPs."""
        warnings: list[str] = []
        if not self.store.has_state(parent_id):
            return [], warnings
        try:
            with StateDB(self.store.workspace(parent_id) / STATE_DB_NAME, read_only=True) as db:
                run = db.get_metadata("run")
                refutations = [r["payload"] for r in db.list_refutations()]
        except Exception:
            return [], warnings
        if not run or not run.get("init_lock"):
            return [], warnings
        parent_lock = InitLock.model_validate(run["init_lock"])
        if parent_lock.physics_domain != child_lock.physics_domain:
            warnings.append(
                f"Parent @project:{parent_id} is {parent_lock.physics_domain}, but this directive is "
                f"{child_lock.physics_domain}; parent refutations were not inherited.")
            return [], warnings
        if parent_lock.substrate != child_lock.substrate:
            warnings.append(
                f"Directive changes substrate from parent's {parent_lock.substrate} to {child_lock.substrate}.")
        parent_targets = {t.name for t in parent_lock.targets}
        child_targets = {t.name for t in child_lock.targets}
        if parent_targets != child_targets:
            warnings.append(
                f"Directive targets {sorted(child_targets)} differ from parent's {sorted(parent_targets)}.")
        compatible = [item for item in refutations
                      if item.get("certificate", {}).get("causal_scope") != "GLOBAL_IRREDUCIBLE"]
        return compatible, warnings

    # ------------------------------------------------------------------ runs
    def preflight_check(self, payload: dict[str, Any]) -> dict[str, Any]:
        """The same free checks a run makes, answered as data so the composer can show a refusal inline."""
        try:
            text, _ = split_tags(str(payload.get("directive") or ""))
            composed = compose(validate_directive(text), normalize_fields(payload.get("fields")), self.evidence.packs())
        except PreflightRefusalError as exc:
            return {"ok": False, "code": exc.code, "detail": exc.reason, "spent_usd": 0.0}
        except ConfigError as exc:
            return {"ok": False, "code": "INVALID_INPUT", "detail": str(exc), "spent_usd": 0.0}
        return {"ok": True, "domain": composed.lock.physics_domain, "applied_fields": list(composed.applied)}

    def start_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        project_id = payload.get("project_id") or None
        meta = self.store.read(project_id) if project_id else None
        text = str(payload.get("directive") or (meta["directive"] if meta else ""))
        text, tagged = split_tags(text)
        parent = payload.get("parent_id") or tagged
        if parent:
            parent_meta = self.store.read(str(parent))
            text = text.strip() or parent_meta["directive"]
        directive = validate_directive(text)
        fields = normalize_fields(payload.get("fields") or (meta["fields"] if meta else None))
        budget = self.runs.cap(payload.get("budget_cap_usd"))
        plan_id, digest = payload.get("plan_id") or None, payload.get("assumptions_digest") or None
        approved: list[str] | None = None
        if plan_id:
            approved = self.plans.verify(str(plan_id), directive, fields, budget, digest, parent_id=str(parent) if parent else None)
        elif digest or payload.get("assumptions_approved"):
            raise ServiceError(400, "ASSUMPTIONS_DIGEST_REQUIRED",
                               "approval is only accepted together with the plan_id and digest of a reviewed ledger")
        if meta and self.store.has_state(project_id):
            raise ServiceError(409, "ALREADY_RUN", "this project already holds a run; resume it or start a new one")
        try:
            composed = compose(directive, fields, self.evidence.packs())
        except PreflightRefusalError as exc:
            if project_id:
                self.store.update(project_id, status=exc.code, exit_code=int(exc.exit_code), note=exc.reason)
            raise
        inherited, warnings = self._inherit_parent(str(parent), composed.lock) if parent else ([], [])
        if meta is None:
            meta = self.store.create(name=str(payload.get("name") or ""), directive=directive, fields=fields,
                                     parent_id=parent, status="QUEUED")
        project_id = meta["project_id"]
        self.store.update(project_id, directive=directive, fields=fields, domain=composed.lock.physics_domain)
        out = self.runs.start(project_id, composed.directive, budget_usd=budget, approved_priors=approved,
                              inherited_refutations=inherited)
        return {**out, "applied_fields": list(composed.applied), "budget_cap_usd": budget,
                "warnings": warnings, "inherited_refutations": len(inherited)}
