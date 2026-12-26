"""Runs the real pipeline on a worker thread and turns what happens into SSE events.

A run_id names one segment: start, resume or approve. Each segment ends with exactly one terminal event.
Pause and stop are cooperative: the engine polls between cycles, checkpoints and returns.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from typing import Any

from metafax_agent.control.live_pipeline import DEFAULT_MAX_CYCLES, resume_pipeline, run_pipeline
from metafax_agent.docs_writer.progress_log import append_log
from metafax_agent.docs_writer.synthesis_dossier import STATE_DB_NAME, publish
from metafax_agent.schemas.errors import MetafaxError
from metafax_agent.service.config import ServerConfig
from metafax_agent.service.errors import ServiceError, not_found
from metafax_agent.service.project_service import ACTIVE, AWAITING, ProjectStore, can_resume
from metafax_agent.service.sse_v2 import EventBroker
from metafax_agent.storage.sealing import SealTag, seal_jcs
from metafax_agent.storage.state_db import StateDB

log = logging.getLogger("metafax.run")
MAX_ACTIVE_RUNS = 2
MAX_CYCLE_LIMIT = 500


def approval_digest(assumptions: list[str]) -> str:
    return seal_jcs(SealTag.CHECKPOINT_STATE, {"assumptions": sorted(assumptions)})


def classify(line: str) -> tuple[str, str]:
    """(stage chip, mark) for one progress line. Marks: ok, witness, fail, info."""
    if " seed " in line:
        return "SEED", "ok" if "CERTIFIED" in line else "witness"
    if "calling" in line:
        return ("REASON" if "stage_a" in line else "FORMAT"), "info"
    if "reused a completed call" in line:
        return "LEDGER", "ok"
    if "gates rejected" in line or "malformed" in line:
        return "VERIFY", "fail"
    if "(exit " in line:
        return "VERDICT", "ok" if "CERTIFIED" in line else "witness"
    if "Protected Closing Reserve" in line:
        return "BUDGET", "witness"
    if re.match(r"cycle \d+ \S+: d=", line):
        return "PROBE", "ok" if "CERTIFIED" in line else "witness"
    if line.startswith("cycle ") and "PROVIDER_" in line:
        return "PROVIDER", "fail"
    return "STEP", "info"


class RunManager:
    def __init__(self, store: ProjectStore, config: ServerConfig, broker: EventBroker) -> None:
        self.store, self.config, self.broker = store, config, broker
        self._lock = threading.RLock()
        self._threads: dict[str, threading.Thread] = {}
        self._signals: dict[str, str] = {}
        self._projects: dict[str, str] = {}
        for meta in store.list():
            for run in meta["runs"]:
                self._projects[run["run_id"]] = meta["project_id"]
            if meta["status"] in ACTIVE:  # left over from a server that died
                store.update(meta["project_id"], status="INTERRUPTED")

    # ------------------------------------------------------------------ queries
    def is_alive(self, run_id: str) -> bool:
        thread = self._threads.get(run_id)
        return thread is not None and thread.is_alive()

    def project_of(self, run_id: str) -> str:
        project_id = self._projects.get(run_id)
        if project_id is None:
            raise not_found("run")
        return project_id

    def busy(self, project_id: str) -> bool:
        return any(self.is_alive(r) for r, p in self._projects.items() if p == project_id)

    def get(self, run_id: str) -> dict[str, Any]:
        meta = self.store.read(self.project_of(run_id))
        record, _ = self.store.outcome(meta["project_id"])
        out = {
            "run_id": run_id, "project_id": meta["project_id"], "running": self.is_alive(run_id),
            "status": meta["status"], "cycles": meta["cycles"], "settled_usd": meta["settled_usd"],
            "cap_usd": meta["cap_usd"], "exit_code": meta["exit_code"], "note": meta["note"],
            "telemetry": meta["telemetry"], "resumable": can_resume(meta) and self.store.has_state(meta["project_id"]),
            "approval": None,
        }
        if meta["status"] == AWAITING and record:
            out["approval"] = {
                "assumptions": record["assumptions"], "pending": record["pending_assumptions"],
                "assumptions_digest": approval_digest(record["assumptions"]), "reason": record["note"],
            }
        return out

    # ------------------------------------------------------------------ commands
    def cap(self, requested: Any) -> float:
        try:
            value = float(requested) if requested not in (None, "") else self.config.max_run_usd
        except (TypeError, ValueError) as exc:
            raise ServiceError(400, "BAD_REQUEST", "budget_cap_usd must be a number") from exc
        if not value >= 0:
            raise ServiceError(400, "BAD_REQUEST", "budget_cap_usd must be zero or more")
        return min(value, self.config.max_run_usd)

    def _launch(self, project_id: str, kind: str, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            if self.busy(project_id):
                raise ServiceError(409, "RUN_IN_PROGRESS", "this project already has a run in progress")
            if sum(1 for r in self._threads if self.is_alive(r)) >= MAX_ACTIVE_RUNS:
                raise ServiceError(409, "SERVER_BUSY", f"{MAX_ACTIVE_RUNS} runs are already in progress")
            run_id = f"r-{uuid.uuid4().hex[:12]}"
            self._projects[run_id] = project_id
            meta = self.store.read(project_id)
            self.store.update(project_id, status="RUNNING", note="", integrity=None,
                              runs=meta["runs"] + [{"run_id": run_id, "kind": kind, "started_at": time.time()}])
            self.broker.open_run(run_id)
            thread = threading.Thread(target=self._work, args=(run_id, project_id, kind), kwargs=kwargs, daemon=True)
            self._threads[run_id] = thread
            thread.start()
        return {"run_id": run_id, "project_id": project_id, "status": "RUNNING"}

    def start(self, project_id: str, directive: str, *, budget_usd: float, approved_priors: list[str] | None,
              inherited_refutations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        self.store.update(project_id, cap_usd=budget_usd, approved_priors=approved_priors)
        return self._launch(project_id, "run", directive=directive, budget_usd=budget_usd,
                            approved_priors=approved_priors, inherited_refutations=inherited_refutations)

    def resume(self, run_id: str, budget_usd: Any = None, *, confirm_increase: bool = False,
               max_cycles: Any = None) -> dict[str, Any]:
        project_id = self.project_of(run_id)
        meta = self.store.read(project_id)
        if meta["status"] == AWAITING:
            raise ServiceError(409, "APPROVAL_REQUIRED", "this run is waiting for the assumptions ledger to be approved",
                               "POST /api/v1/runs/{id}/approve with the assumptions_digest")
        if not can_resume(meta) or not self.store.has_state(project_id):
            raise ServiceError(409, "NOTHING_TO_RESUME", f"a run in state {meta['status']} cannot be resumed")
        if max_cycles is not None and (type(max_cycles) is not int or not 1 <= max_cycles <= MAX_CYCLE_LIMIT):
            raise ServiceError(400, "INVALID_MAX_CYCLES", f"max_cycles must be a whole number from 1 to {MAX_CYCLE_LIMIT}")
        if max_cycles is None and meta.get("stop_reason") == "MAX_CYCLES":  # resuming such a stop means more cycles
            max_cycles = min(meta["cycles"] + DEFAULT_MAX_CYCLES, MAX_CYCLE_LIMIT)
        cap = None if budget_usd in (None, "") else self.cap(budget_usd)
        stored = meta.get("cap_usd")
        if cap is not None and stored is not None and cap > stored + 1e-12 and confirm_increase is not True:
            raise ServiceError(409, "CAP_INCREASE_NOT_CONFIRMED",
                               f"this run is capped at ${stored:g}; resuming at ${cap:g} would raise it",
                               "omit budget_cap_usd to keep the cap, or send confirm_cap_increase: true")
        if cap is not None:
            self.store.update(project_id, cap_usd=cap)
        return self._launch(project_id, "resume", budget_usd=cap, approve=False, max_cycles=max_cycles)

    def approve(self, run_id: str, digest: str | None) -> dict[str, Any]:
        project_id = self.project_of(run_id)
        meta = self.store.read(project_id)
        record, _ = self.store.outcome(project_id)
        if meta["status"] != AWAITING or record is None:
            raise ServiceError(409, "NOT_AWAITING_APPROVAL", "this run is not waiting for an approval")
        if not digest:
            raise ServiceError(400, "ASSUMPTIONS_DIGEST_REQUIRED", "approval needs the digest of the ledger you reviewed")
        if digest != approval_digest(record["assumptions"]):
            raise ServiceError(409, "ASSUMPTIONS_DIGEST_MISMATCH", "the ledger changed; review it again before approving")
        return self._launch(project_id, "resume", budget_usd=None, approve=True)

    def signal(self, run_id: str, kind: str) -> dict[str, Any]:
        self.project_of(run_id)
        if not self.is_alive(run_id):
            raise ServiceError(409, "RUN_NOT_RUNNING", "there is no running worker to signal")
        self._signals[run_id] = kind
        self.broker.publish(run_id, "step_log", {
            "stage": "CONTROL", "mark": "info", "text": f"{kind.lower()} requested; stopping cooperatively"})
        return {"run_id": run_id, "requested": kind}

    def wait(self, run_id: str, timeout: float = 120.0) -> None:
        thread = self._threads.get(run_id)
        if thread:
            thread.join(timeout)

    # ------------------------------------------------------------------ worker
    def _close(self, project_id: str, run_id: str) -> None:
        """Freeze the run's duration; later edits to the project must not extend it."""
        runs = self.store.read(project_id)["runs"]
        self.store.update(project_id, runs=[{**r, "ended_at": time.time()} if r["run_id"] == run_id else r for r in runs])

    def _scrub(self, text: str) -> str:
        """No host paths or keys in anything sent to the browser."""
        text = text.replace(str(self.store.root), "<projects>")
        if self.config.secret:
            text = text.replace(self.config.secret, "[REDACTED]")
        return text[:400]

    def _work(self, run_id: str, project_id: str, kind: str, *, directive: str = "", budget_usd: float | None = None,
              approved_priors: list[str] | None = None, approve: bool = False,
              inherited_refutations: list[dict[str, Any]] | None = None, max_cycles: int | None = None) -> None:
        workspace = self.store.workspace(project_id)

        def say(line: str) -> None:
            stage, mark = classify(line)
            self.broker.publish(run_id, "step_log", {"stage": stage, "mark": mark, "text": self._scrub(line)})

        def on_event(event: str, data: dict[str, Any]) -> None:
            self.broker.publish(run_id, event, data)
            if event == "telemetry":
                self.store.update(project_id, telemetry=data, cycles=data["cycle"], settled_usd=data["spent_usd"])

        common = {"progress": say, "on_event": on_event, "control": lambda: self._signals.get(run_id)}
        factory = self.config.provider_factory(say, should_cancel=lambda: self._signals.get(run_id) == "STOP")
        try:
            if kind == "run":
                outcome = run_pipeline(
                    directive, workspace, budget_usd=budget_usd or 0.0, provider_factory=factory,
                    packs_dir=self.config.packs_dir, approved_priors=approved_priors,
                    inherited_refutations=inherited_refutations,
                    provider_info={"name": self.config.provider, "pricing": self.config.pricing}, **common)
            else:
                outcome = resume_pipeline(
                    workspace, provider_factory=factory, budget_usd=budget_usd, approve_assumptions=approve,
                    packs_dir=self.config.packs_dir, max_cycles=max_cycles, **common)
            publish(workspace)
            with StateDB(workspace / STATE_DB_NAME) as db:
                spent = db.billing_total_usd()
            append_log(workspace, kind, outcome.record, spent)
            record = outcome.record
            self._close(project_id, run_id)
            self.store.update(
                project_id, status=outcome.verdict, exit_code=outcome.exit_code, cycles=record["cycles"],
                settled_usd=spent, note=self._scrub(record["note"]), stop_reason=record.get("stop_reason", ""))
            if outcome.verdict == AWAITING:
                self.broker.publish(run_id, "assumptions", {
                    "assumptions": record["assumptions"], "pending": record["pending_assumptions"],
                    "assumptions_digest": approval_digest(record["assumptions"])})
            self.broker.publish(run_id, "run_completed", {
                "verdict": outcome.verdict, "exit_code": outcome.exit_code, "cycles": record["cycles"],
                "spent_usd": spent, "note": self._scrub(record["note"])}, terminal=True)
        except MetafaxError as exc:
            self._fail(run_id, project_id, getattr(exc, "code", type(exc).__name__), str(exc), int(exc.exit_code))
        except Exception as exc:  # reported as what it is; the traceback stays in the server log
            log.exception("run %s failed", run_id)
            self._fail(run_id, project_id, "INTERNAL_ERROR", type(exc).__name__, 1)
        finally:
            self._signals.pop(run_id, None)

    def _fail(self, run_id: str, project_id: str, code: str, detail: str, exit_code: int) -> None:
        self._close(project_id, run_id)
        self.store.update(project_id, status="FAILED", exit_code=exit_code, note=self._scrub(detail))
        self.broker.publish(run_id, "run_failed", {"code": code, "detail": self._scrub(detail), "exit_code": exit_code},
                            terminal=True)
