"""Offline workspace audit: seals, frozen core, manifest, billing chain, dossier re-render and re-verification."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from metafax_agent.composition.frozen_bridge import verify_frozen_core
from metafax_agent.consistency.infeasibility_prover import prove_physical_infeasibility
from metafax_agent.control.preflight_scope import preflight
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.docs_writer.synthesis_dossier import DIRECTIVE_NAME, DOSSIER_NAME, STATE_DB_NAME, render_dossier
from metafax_agent.schemas.errors import ConfigError, MetafaxError, SealingError
from metafax_agent.schemas.metair import InitLock, MetaIR
from metafax_agent.sim.evaluate import evaluate_physics
from metafax_agent.sim.parity_32pt import run_parity
from metafax_agent.sim.process_dag import verify_process
from metafax_agent.storage.manifest import MANIFEST_NAME, RunManifest
from metafax_agent.storage.sealing import SealTag, seal_bytes, seal_jcs
from metafax_agent.storage.state_db import StateDB

META_NAME = "project_meta.json"


def require_workspace(workspace: str | Path) -> Path:
    root = Path(workspace)
    if (root / STATE_DB_NAME).is_file():
        return root
    if (root / META_NAME).is_file() and (root / "workspace" / STATE_DB_NAME).is_file():
        return root / "workspace"
    raise ConfigError(f"no run found in {root}")


def _check(condition: bool, what: str) -> None:
    if not condition:
        raise SealingError(what)


def audit_workspace(workspace: str | Path, packs_dir: str | Path | None = None) -> dict[str, Any]:
    """Raise SealingError (exit 6) on any mismatch; otherwise return a summary of what was verified."""
    root = require_workspace(workspace)
    if not (root / MANIFEST_NAME).exists() and not (root / DOSSIER_NAME).exists():
        with StateDB(root / STATE_DB_NAME) as db:
            if db.get_metadata("outcome") is None:
                raise ConfigError("the run has not published a verdict yet; use `metafax resume`")
    try:
        return _audit(root, packs_dir)
    except MetafaxError:
        raise
    except (sqlite3.DatabaseError, ValueError, KeyError, TypeError) as exc:
        raise SealingError(f"the workspace cannot be read back: {type(exc).__name__}: {str(exc)[:200]}") from exc


def _audit(root: Path, packs_dir: str | Path | None) -> dict[str, Any]:
    merkle = verify_frozen_core()
    manifest = RunManifest.read(root)
    _check(manifest.frozen_core_merkle == merkle, "manifest was sealed against a different frozen core")
    for name, tag in ((DOSSIER_NAME, SealTag.SYNTHESIS_DOSSIER), (DIRECTIVE_NAME, SealTag.INIT_LOCK)):
        path = root / name
        _check(path.is_file(), f"{name} is missing")
        _check(seal_bytes(tag, path.read_bytes()) == manifest.artifact_seals.get(name), f"{name} does not match its seal")
    with StateDB(root / STATE_DB_NAME) as db:
        failures = db.verify_integrity()
        _check(not failures, "; ".join(failures[:3]))
        _check(db.billing_head() == (manifest.billing_rows, manifest.billing_head_hash),
               "billing chain head differs from the manifest")
        run, record = db.get_metadata("run"), db.get_metadata("outcome")
        for key, value in (("state:run", run), ("state:outcome", record), ("state:budget", db.get_metadata("budget"))):
            _check(seal_jcs(SealTag.RUN_MANIFEST, value) == manifest.artifact_seals.get(key), f"{key} was altered")
        _check(render_dossier(root, db).encode("utf-8") == (root / DOSSIER_NAME).read_bytes(),
               "the dossier does not re-render from the ledger")
        packs = DataPacks(packs_dir or run.get("packs_dir"))
        calls = len([r for r in db.billing_rows() if r["payload"].get("settled")])
        spent = db.billing_total_usd()
    _check(packs.lock_digest == manifest.data_packs_lock_seal, "data packs differ from the sealed lock")
    lock = InitLock.model_validate(run["init_lock"])
    _check(lock.seal() == manifest.init_lock_seal, "INIT_LOCK seal mismatch")
    try:
        directive = (root / DIRECTIVE_NAME).read_text(encoding="utf-8")
        _check(preflight(directive, run.get("parser_version", 1)).seal() == manifest.init_lock_seal,
               "the directive no longer yields the sealed INIT_LOCK")
    except MetafaxError as exc:
        raise SealingError(f"directive re-check failed: {exc}") from exc
    parity_delta = None
    if record["certified"]:  # re-derive the verdict, do not just trust the stored one
        ir = MetaIR.model_validate(record["certified"]["ir"])
        process, physics = verify_process(ir, packs, process_t_max_k=lock.process_t_max_k), evaluate_physics(ir, lock, packs)
        _check(process.status == "FEASIBLE" and physics.status == "CERTIFIED", "the certified design no longer verifies")
        parity_delta = run_parity(design_points=physics.stacks).max_delta
    else:
        parity_delta = run_parity().max_delta
    if record["verdict"] == "DEFINITIVE_INFEASIBILITY_CERTIFIED":
        cert = prove_physical_infeasibility(lock, packs)
        _check(cert is not None and any(c["cert_blake3"] == cert.cert_blake3 for c in record["certificates"]),
               "the infeasibility certificate no longer reproduces")
    meta_path = root.parent / META_NAME
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SealingError(f"{META_NAME} is corrupted: {type(exc).__name__}") from exc
        _check(isinstance(meta, dict), f"{META_NAME} is not a JSON object")
        if root.parent.name.startswith("p-") and len(root.parent.name) == 10:
            _check(meta.get("project_id") == root.parent.name, f"{META_NAME} project_id disagrees with directory")
        _check(meta.get("status") == record["verdict"], f"{META_NAME} status disagrees with sealed verdict")
        _check(meta.get("cycles") == record["cycles"], f"{META_NAME} cycles disagrees with sealed ledger")
        _check(meta.get("exit_code") == record["exit_code"], f"{META_NAME} exit_code disagrees with sealed verdict")
        _check(abs(float(meta.get("settled_usd", 0.0)) - float(spent)) <= 1e-6,
               f"{META_NAME} settled_usd disagrees with sealed billing chain")
        raw_dir = (root / DIRECTIVE_NAME).read_text(encoding="utf-8").strip()
        _check(meta.get("directive") in (lock.directive_text, raw_dir),
               f"{META_NAME} directive disagrees with sealed INIT_LOCK")
    return {"verdict": record["verdict"], "frozen_core_merkle": merkle, "billing_rows": manifest.billing_rows,
            "settled_usd": spent, "settled_entries": calls, "parity_max_delta": parity_delta}
