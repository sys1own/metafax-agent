"""Projects on disk: one folder per project, one Metafax workspace inside it.

`<projects_dir>/<project_id>/project_meta.json` is the server's own index card. The sealed artefacts live in
`<project_id>/workspace/` and are only ever written by the run pipeline, exactly as the CLI writes them.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from metafax_agent.docs_writer.synthesis_dossier import STATE_DB_NAME
from metafax_agent.service.errors import ServiceError, not_found
from metafax_agent.storage.state_db import StateDB

PROJECT_ID_RE = re.compile(r"^p-[0-9a-f]{8}$")
META_NAME = "project_meta.json"
ACTIVE = ("QUEUED", "RUNNING")
RESUMABLE = ("PAUSED_BY_OPERATOR", "STOPPED_BY_OPERATOR", "BUDGET_EXHAUSTED_CHECKPOINTED", "INCONCLUSIVE_UNVERIFIED",
             "INTERRUPTED", "FAILED")
AWAITING = "PAUSED_AWAITING_ASSUMPTION_APPROVAL"


def can_resume(meta: dict[str, Any]) -> bool:
    """Checkpointed runs that more work can continue, including one stopped only by its probe-cycle limit."""
    status = meta["status"]
    return status in RESUMABLE or (status == "STALLED_CIRCUIT_BREAKER" and meta.get("stop_reason") == "MAX_CYCLES")


def verdict_group(status: str) -> str:
    """The semantic pill a project card shows."""
    if status in ("GOAL_ACHIEVED_CERTIFIED", "PARETO_CONVERGED_CERTIFIED", "FRONTIER_EXHAUSTED_CERTIFIED"):
        return "CERTIFIED"
    if status in ("DEFINITIVE_INFEASIBILITY_CERTIFIED", "VERIFIED_FALSIFICATION"):
        return "INFEASIBLE_PROOF"
    if status in ("BUDGET_EXHAUSTED_CHECKPOINTED", "PAUSED_BY_OPERATOR", "STOPPED_BY_OPERATOR", "INTERRUPTED"):
        return "CHECKPOINTED"
    if status == AWAITING:
        return "AWAITING_APPROVAL"
    if status.startswith("REFUSED"):
        return "REFUSED"
    if status in ACTIVE:
        return "RUNNING"
    if status == "DRAFT":
        return "DRAFT"
    if status == "TAMPERED":
        return "TAMPERED"
    return "UNCERTIFIED"


class ProjectStore:
    def __init__(self, projects_dir: str | Path) -> None:
        self.root = Path(projects_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.trash_root = self.root / ".trash"
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ paths
    def path(self, project_id: str, *, trashed: bool = False) -> Path:
        if not PROJECT_ID_RE.match(project_id or ""):
            raise not_found("project")
        found = (self.trash_root if trashed else self.root) / project_id
        if not (found / META_NAME).is_file():
            raise not_found(f"project {project_id}")
        return found

    def workspace(self, project_id: str) -> Path:
        return self.path(project_id) / "workspace"

    def has_state(self, project_id: str) -> bool:
        return (self.workspace(project_id) / STATE_DB_NAME).is_file()

    # ------------------------------------------------------------------ metadata
    def read(self, project_id: str, *, trashed: bool = False) -> dict[str, Any]:
        try:
            data = json.loads((self.path(project_id, trashed=trashed) / META_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ServiceError(422, "TAMPERED", f"project_meta.json is unreadable: {type(exc).__name__}") from exc
        if not isinstance(data, dict):
            raise ServiceError(422, "TAMPERED", "project_meta.json is not a JSON object")
        return data

    def _write(self, folder: Path, meta: dict[str, Any]) -> None:
        tmp = folder / f".{META_NAME}.tmp"
        tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, folder / META_NAME)

    def update(self, project_id: str, **changes: Any) -> dict[str, Any]:
        with self._lock:
            meta = self.read(project_id)
            meta.update(changes, updated_at=time.time())
            self._write(self.path(project_id), meta)
            return meta

    def create(self, *, name: str, directive: str, fields: dict[str, Any], parent_id: str | None = None,
               status: str = "DRAFT") -> dict[str, Any]:
        with self._lock:
            project_id = f"p-{uuid.uuid4().hex[:8]}"
            folder = self.root / project_id
            folder.mkdir()
            words = " ".join(directive.split())
            if len(words) > 64:
                words = words[:64].rsplit(" ", 1)[0] + "\u2026"
            title = (name or words or "Untitled task").strip()[:80]
            meta = {
                "project_id": project_id, "name": title, "directive": directive, "fields": fields,
                "parent_id": parent_id, "status": status, "created_at": time.time(), "updated_at": time.time(),
                "runs": [], "cycles": 0, "settled_usd": 0.0, "cap_usd": None, "exit_code": None, "domain": None,
                "integrity": None, "note": "", "approved_priors": None, "telemetry": None, "aux_usd": 0.0,
            }
            self._write(folder, meta)
            return meta

    def reconcile(self, meta: dict[str, Any]) -> dict[str, Any]:
        """Derive authoritative run fields from sealed state.db and flag TAMPERED when project_meta.json disagrees."""
        project_id = meta.get("project_id", "")
        if meta.get("status") in ACTIVE or not PROJECT_ID_RE.match(project_id):
            return meta
        db_path = self.root / project_id / "workspace" / STATE_DB_NAME
        if not db_path.is_file():
            return meta
        try:
            with StateDB(db_path, read_only=True) as db:
                record = db.get_metadata("outcome")
                run = db.get_metadata("run")
                spent = db.billing_total_usd()
        except (sqlite3.DatabaseError, ValueError, KeyError, TypeError):
            return {**meta, "status": "TAMPERED", "integrity": "TAMPERED"}
        if not record:
            return meta
        tampered = (
            meta.get("status") != record["verdict"]
            or meta.get("cycles") != record["cycles"]
            or meta.get("exit_code") != record["exit_code"]
            or abs(float(meta.get("settled_usd", 0.0)) - float(spent)) > 1e-6
        )
        if not tampered and run and run.get("init_lock"):
            sealed_dir = str(run["init_lock"].get("directive_text") or "")
            if sealed_dir and meta.get("directive") != sealed_dir:
                tampered = True
        if tampered:
            return {
                **meta,
                "status": "TAMPERED",
                "integrity": "TAMPERED",
                "exit_code": record["exit_code"],
                "cycles": record["cycles"],
                "settled_usd": spent,
            }
        return {
            **meta,
            "status": record["verdict"],
            "exit_code": record["exit_code"],
            "cycles": record["cycles"],
            "settled_usd": spent,
        }

    def list(self, *, include_trashed: bool = False) -> list[dict[str, Any]]:
        roots = [(self.root, False)] + ([(self.trash_root, True)] if include_trashed else [])
        out = []
        for root, trashed in roots:
            if not root.is_dir():
                continue
            for folder in root.iterdir():
                if not (PROJECT_ID_RE.match(folder.name) and (folder / META_NAME).is_file()):
                    continue
                try:
                    meta = json.loads((folder / META_NAME).read_text(encoding="utf-8"))
                    if not isinstance(meta, dict):
                        raise ValueError("not a dict")
                except (OSError, ValueError):
                    out.append({
                        "project_id": folder.name, "name": folder.name, "directive": "", "fields": {},
                        "parent_id": None, "status": "TAMPERED", "integrity": "TAMPERED", "created_at": 0.0,
                        "updated_at": 0.0, "runs": [], "cycles": 0, "settled_usd": 0.0, "cap_usd": None,
                        "exit_code": None, "domain": None, "note": "project_meta.json is corrupted",
                        "trashed": trashed, "group": "TAMPERED",
                    })
                    continue
                if not trashed:
                    if meta.get("project_id") != folder.name:
                        meta = {**meta, "project_id": folder.name, "status": "TAMPERED", "integrity": "TAMPERED"}
                    else:
                        meta = self.reconcile(meta)
                out.append({**meta, "trashed": trashed, "group": verdict_group(meta["status"])})
        return sorted(out, key=lambda m: -m["created_at"])

    # ------------------------------------------------------------------ trash
    def trash(self, project_id: str) -> dict[str, Any]:
        with self._lock:
            meta = self.read(project_id)
            if meta["status"] in ACTIVE:
                raise ServiceError(409, "RUN_IN_PROGRESS", "stop the run before moving the project to the trash")
            self.trash_root.mkdir(exist_ok=True)
            shutil.move(str(self.path(project_id)), str(self.trash_root / project_id))
            return {**meta, "trashed": True}

    def restore(self, project_id: str) -> dict[str, Any]:
        with self._lock:
            source = self.path(project_id, trashed=True)
            shutil.move(str(source), str(self.root / project_id))
            return {**self.read(project_id), "trashed": False}

    # ------------------------------------------------------------------ state
    def outcome(self, project_id: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """(outcome record, run metadata) read without touching the workspace."""
        if not self.has_state(project_id):
            return None, None
        try:
            with StateDB(self.workspace(project_id) / STATE_DB_NAME, read_only=True) as db:
                return db.get_metadata("outcome"), db.get_metadata("run")
        except sqlite3.OperationalError:
            if self.read(project_id)["status"] == "RUNNING":  # the worker is still creating the tables
                return None, None
            raise
