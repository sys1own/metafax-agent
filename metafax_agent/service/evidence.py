"""Read views, audit, unsealed spec and exports for one project. Nothing here changes a sealed file."""

from __future__ import annotations

import io
import json
import logging
import re
import sqlite3
import zipfile
from pathlib import Path
from typing import Any

from metafax_agent.composition.archetypes import registry
from metafax_agent.composition.frozen_bridge import verify_frozen_core
from metafax_agent.control.compose import SUBSTRATES
from metafax_agent.control.live_pipeline import DIRECTIVE_NAME
from metafax_agent.control.probe import certified_domain, process_flow
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.docs_writer.audit import audit_workspace
from metafax_agent.docs_writer.process_spec import SPEC_NAME, write_spec
from metafax_agent.docs_writer.progress_log import LOG_NAME
from metafax_agent.docs_writer.synthesis_dossier import DOSSIER_NAME, STATE_DB_NAME
from metafax_agent.schemas.errors import ConfigError, MetafaxError, SealingError
from metafax_agent.schemas.metair import InitLock, MetaIR
from metafax_agent.service.config import ServerConfig
from metafax_agent.service.errors import ServiceError
from metafax_agent.service.meter import SideMeter
from metafax_agent.service.project_service import ProjectStore
from metafax_agent.sim.pareto import bragg_grid
from metafax_agent.sim.parity_32pt import run_parity
from metafax_agent.storage.manifest import MANIFEST_NAME, RunManifest
from metafax_agent.storage.sealing import SealTag, seal_bytes
from metafax_agent.storage.state_db import StateDB

log = logging.getLogger("metafax.evidence")
SPEC_SYSTEM = (
    "You add engineering commentary to a fabrication process for a metamaterial. It is unverified advice, not part of "
    "any certificate. Return JSON {\"commentary_markdown\": string}: at most 250 words on process risks, metrology and "
    "handling order, in Markdown. Do not restate certified numbers as your own, do not claim anything is verified. "
    "Write any formula in plain Unicode text: no LaTeX and no backslash anywhere."
)
ARCHETYPE_LABEL = "archetypes"
_KEYLIKE = re.compile(rb"sk-[A-Za-z0-9]{16,}")
DOMAINS = (
    ("OPTICAL", "Optical / Photonic"), ("ACOUSTIC", "Acoustic / Phononic"), ("MECHANICAL", "Mechanical Lattice"),
    ("THERMAL", "Thermal"), ("RF_THZ", "Passive RF / THz"),
)


def _json(content: str) -> dict[str, Any]:
    """Models sometimes emit a lone backslash (from LaTeX) inside a string, which is not valid JSON."""
    try:
        return json.loads(content)
    except ValueError:
        return json.loads(re.sub(r'(?<!\\)\\(?![\\"/])', r"\\\\", content))



def _certified_point(member: dict[str, Any]) -> dict[str, Any]:
    """One certified frontier member as the Pareto chart draws it."""
    keys = ("family_id", "label", "tool", "n_pairs", "property", "worst_value", "steps", "t_peak_k", "size",
            "size_unit", "certificate_seal")
    return {"certified": True, "dominated": False, **{k: member[k] for k in keys}}

class Evidence:
    def __init__(self, config: ServerConfig, store: ProjectStore, meter: SideMeter) -> None:
        self.config, self.store, self.meter = config, store, meter
        self._parity: dict[str, Any] | None = None

    def packs(self) -> DataPacks:
        return DataPacks(self.config.packs_dir)

    # ------------------------------------------------------------------ server facts
    def capabilities(self) -> dict[str, Any]:
        try:
            packs = self.packs()
            pack_info = {"ok": True, "lock_digest": packs.lock_digest, "detail": ""}
            covered = {d["physics_domain"] for d in packs.dags}
        except MetafaxError as exc:
            packs, covered = None, set()
            pack_info = {"ok": False, "lock_digest": None, "detail": str(exc)[:300]}
        if self._parity is None:
            try:
                report = run_parity()
                self._parity = {"ready": True, "points": report.points, "max_delta": report.max_delta, "detail": ""}
            except MetafaxError as exc:  # not cached: installing Rust fixes it without a restart
                return self._capabilities(
                    pack_info, covered, {"ready": False, "points": 0, "max_delta": None, "detail": str(exc)[:300]})
        return self._capabilities(pack_info, covered, self._parity)

    def _capabilities(self, pack_info: dict, covered: set, native: dict) -> dict[str, Any]:
        return {
            "domains": [{"id": d, "label": label, "available": d in covered,
                         "reason": "" if d in covered else "no reference data is sealed for this domain"}
                        for d, label in DOMAINS],
            ARCHETYPE_LABEL: sorted(registry()),
            "native_runtime": native, "data_packs": pack_info, "provider": self.config.provider_status(),
            "max_run_usd": self.config.max_run_usd, "frozen_core_merkle": verify_frozen_core(),
        }

    def pack_listing(self) -> dict[str, Any]:
        packs = self.packs()
        return {
            "lock_digest": packs.lock_digest, "substrates": list(SUBSTRATES), "solids": sorted(packs.solids),
            "optical_materials": sorted(packs.optical), "acoustic_materials": sorted(packs.jca),
            "operators": [
                {"operator_id": o.operator_id, "op_class": o.op_class, "material": o.deposits_material,
                 "t_process_k": o.t_process_k, "d_min_nm": o.d_min_nm}
                for _, o in sorted(packs.operators.items())],
        }

    # ------------------------------------------------------------------ guards
    def _idle(self, project_id: str) -> dict[str, Any]:
        meta = self.store.read(project_id)
        if meta["status"] in ("QUEUED", "RUNNING"):
            raise ServiceError(409, "RUN_IN_PROGRESS", "wait for the run to finish or stop it first")
        return meta

    def _audit(self, project_id: str) -> dict[str, Any]:
        workspace = self.store.workspace(project_id)
        try:
            summary = audit_workspace(workspace, self.config.packs_dir)
        except SealingError as exc:
            self.store.update(project_id, integrity="TAMPERED")
            raise ServiceError(422, "TAMPERED", str(exc).replace(str(self.store.root), "<projects>")[:300]) from exc
        except ConfigError as exc:
            raise ServiceError(422, "NOT_PUBLISHED", str(exc).replace(str(self.store.root), "<projects>")[:300]) from exc
        meta = self.store.read(project_id)
        record, _ = self.store.outcome(project_id)
        if record and (
            meta.get("status") != record["verdict"]
            or meta.get("cycles") != record["cycles"]
            or meta.get("exit_code") != record["exit_code"]
            or abs(float(meta.get("settled_usd", 0.0)) - float(summary["settled_usd"])) > 1e-6
        ):
            self.store.update(project_id, integrity="TAMPERED")
            raise ServiceError(422, "TAMPERED", "project_meta.json disagrees with sealed state.db")
        self.store.update(project_id, integrity="VERIFIED")
        return summary

    def certified(self, project_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """Outcome and run metadata of an audit-clean certified project, else 422."""
        self._idle(project_id)
        if not self.store.has_state(project_id):
            raise ServiceError(422, "DRAFT_PROJECT", "this project has not been run")
        self._audit(project_id)
        record, run = self.store.outcome(project_id)
        if not record or not record["certified"]:
            verdict = record["verdict"] if record else "none"
            raise ServiceError(422, "NOT_CERTIFIED", f"there is no certified design (verdict {verdict})")
        return record, run

    # ------------------------------------------------------------------ views
    def dossier(self, project_id: str) -> dict[str, Any]:
        self.store.path(project_id)
        workspace = self.store.workspace(project_id)
        path = workspace / DOSSIER_NAME
        if not path.is_file():
            raise ServiceError(404, "NO_DOSSIER", "no dossier has been published for this project yet")
        content = path.read_bytes()
        try:
            expected = RunManifest.read(workspace).artifact_seals.get(DOSSIER_NAME)
        except (MetafaxError, OSError, ValueError, KeyError, TypeError):
            expected = None
        seal = seal_bytes(SealTag.SYNTHESIS_DOSSIER, content)
        out: dict[str, Any] = {
            "markdown": content.decode("utf-8", errors="replace"), "seal": seal, "seal_matches": seal == expected,
            "tag": "0x16", "verdict": None, "lock": None, "certified": None, "certificates": [], "process": [],
            "diagnosis": None,
        }
        try:
            record, run = self.store.outcome(project_id)
            if record and run:
                out.update(verdict=record["verdict"], lock=run["init_lock"], certificates=record["certificates"],
                           diagnosis=record.get("diagnosis"))
                if record["certified"]:
                    out["certified"] = {k: record["certified"][k] for k in ("family_id", "label", "results", "t_peak_k")}
                    out["process"] = process_flow(record["certified"]["ir"], self.packs())
        except Exception as exc:  # a damaged ledger must not hide the dossier text; the audit reports the damage
            log.warning("dossier context unreadable for %s: %s", project_id, type(exc).__name__)
        return out

    def frontier(self, project_id: str) -> dict[str, Any]:
        meta = self.store.read(project_id)
        empty = {"status": meta["status"], "cartography": [], "witnesses": [], "certificates": [], "cycle_log": [],
                 "billing": {"total_usd": 0.0, "by_cycle": {}}, "progress_log": "", "pareto": [], "process": [],
                 "domain": meta["domain"]}
        if not self.store.has_state(project_id):
            return empty
        workspace = self.store.workspace(project_id)
        try:
            with StateDB(workspace / STATE_DB_NAME, read_only=True) as db:
                record, run = db.get_metadata("outcome"), db.get_metadata("run")
                checkpoint = db.latest_checkpoint()
                billing = {"total_usd": db.billing_total_usd(), "by_cycle": db.billing_by_cycle()}
                refutations = [r["payload"]["certificate"] for r in db.list_refutations()]
                cells = db.list_rows("mome_cvt_cells")
        except Exception as exc:
            if meta["status"] == "RUNNING" and isinstance(exc, sqlite3.OperationalError):
                return empty  # the worker is still creating the tables
            raise ServiceError(422, "TAMPERED", f"the ledger cannot be read ({type(exc).__name__})") from exc
        state = checkpoint["payload"] if checkpoint else {}
        running = meta["status"] in ("QUEUED", "RUNNING")
        if record and not running:
            branches = record["branches"]
            witnesses, certificates, cycle_log = record.get("witnesses", []), record["certificates"], record["cycle_log"]
        else:
            branches = [{**b, "family_id": k} for k, b in sorted(state.get("branches", {}).items())]
            witnesses, certificates, cycle_log = state.get("witnesses", []), refutations, state.get("cycle_log", [])
        steps = {k: len(v["ir"]["process"]) for k, v in state.get("branches", {}).items()}
        walls = {w["family_id"]: w["witness"]["primary_gap_type"] for w in witnesses}
        for cert in certificates:
            walls.setdefault(cert["family_id"], cert["cert_kind"])
        elites: dict[str, int] = {}
        for cell in cells:
            family = cell["payload"].get("family_id", "")
            elites[family] = elites.get(family, 0) + 1
        out = {
            **empty,
            "cartography": [
                {"family_id": b["family_id"], "label": b["label"], "status": b["status"], "distance": b["distance"],
                 "forward_depth": b["depth"], "reverse_steps": steps.get(b["family_id"]), "visits": b["visits"],
                 "open_wall": "" if b["status"] == "CERTIFIED" else walls.get(b["family_id"], ""),
                 "elites": elites.get(b["family_id"], 0)} for b in branches],
            "witnesses": witnesses, "certificates": certificates, "cycle_log": cycle_log, "billing": billing,
        }
        log_path = workspace / LOG_NAME
        if log_path.is_file():
            out["progress_log"] = log_path.read_text(encoding="utf-8", errors="replace")[-20000:]
        if run:
            packs = self.packs()
            lock = InitLock.model_validate(run["init_lock"])
            out["domain"] = lock.physics_domain
            if record and record["pareto"]:
                out["pareto"] = [_certified_point(p) for p in record["pareto"]]
            elif lock.physics_domain == "OPTICAL" and lock.named_architecture == "bragg" and lock.band_lo is not None:
                ceiling = lock.process_t_max_k or float("inf")
                if any(x.material == "OPTICAL_POLYMER" for x in lock.existing_layers):
                    ceiling = min(ceiling, packs.operator("PECVD_TIO2_620K").t_process_k - 1)
                tools = [t for t in ("PECVD_TIO2_620K", "PEALD_TIO2_343K", "IBSD_TIO2_350K")
                         if packs.operator(t).t_process_k <= ceiling]
                out["pareto"] = bragg_grid(packs, (lock.band_lo, lock.band_hi), tools) if tools else []
            if record and record["certified"]:
                out["process"] = process_flow(record["certified"]["ir"], packs)
                out["certified_domain"] = certified_domain(
                    MetaIR.model_validate(record["certified"]["ir"]), lock, packs)
        return out

    # ------------------------------------------------------------------ audit and spec
    def audit(self, project_id: str) -> dict[str, Any]:
        self._idle(project_id)
        if not self.store.has_state(project_id):
            raise ServiceError(422, "DRAFT_PROJECT", "this project has not been run")
        summary = self._audit(project_id)
        record, _ = self.store.outcome(project_id)
        parity = (record or {}).get("certified") or {}
        manifest = RunManifest.read(self.store.workspace(project_id))
        return {
            "clean": True, **summary, "parity_points": parity.get("parity", {}).get("points", 32),
            "dossier_seal": manifest.artifact_seals.get(DOSSIER_NAME),
            "seal_tags": "0x01-0x65", "frozen_core": "verified", "billing_chain": "verified",
        }

    def get_spec(self, project_id: str) -> dict[str, Any]:
        meta = self.store.read(project_id)
        path = self.store.workspace(project_id) / SPEC_NAME
        return {"exists": path.is_file(), "sealed": False, "aux_usd": meta["aux_usd"],
                "markdown": path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""}

    def make_spec(self, project_id: str, *, commentary: bool) -> dict[str, Any]:
        record, _ = self.certified(project_id)
        path = write_spec(self.store.workspace(project_id), self.config.packs_dir)
        cost, note = 0.0, ""
        if commentary and self.config.provider == "deepseek" and self.config.provider_status()["ready"]:
            facts = {"family": record["certified"]["label"], "process": record["certified"]["ir"]["process"],
                     "assumptions": record["assumptions"][:8]}
            try:
                content, cost, model = self.meter.ask(SPEC_SYSTEM, json.dumps(facts), label="spec", max_tokens=900)
                text = str(_json(content).get("commentary_markdown", "")).strip()[:4000]
                if text:
                    with path.open("a", encoding="utf-8", newline="\n") as fh:
                        fh.write(f"\n## Model commentary (unverified, {model})\n\n{text}\n")
                self.store.update(project_id, aux_usd=round(self.store.read(project_id)["aux_usd"] + cost, 8))
            except (ServiceError, ValueError, AttributeError) as exc:
                note = f"the deterministic spec was written; commentary was not added ({getattr(exc, 'code', 'bad output')})"
        elif commentary:
            note = "no live model is configured; the deterministic spec was written"
        return {**self.get_spec(project_id), "commentary_cost_usd": cost, "note": note}

    # ------------------------------------------------------------------ exports
    def _scan(self, name: str, data: bytes) -> None:
        needles = [str(self.store.root).encode(), str(Path.home()).encode() + b"/"]
        if self.config.secret and len(self.config.secret) >= 8:
            needles.append(self.config.secret.encode())
        if any(n in data for n in needles) or _KEYLIKE.search(data):
            raise ServiceError(409, "EXPORT_LEAK_DETECTED", f"{name} contains a host path or a key; nothing was exported")

    def bundle(self, project_id: str) -> bytes:
        self._idle(project_id)
        if not self.store.has_state(project_id):
            raise ServiceError(422, "DRAFT_PROJECT", "this project has not been run")
        self._audit(project_id)
        workspace = self.store.workspace(project_id)
        with StateDB(workspace / STATE_DB_NAME):
            pass  # closing checkpoints the write-ahead log into state.db
        names = [DOSSIER_NAME, MANIFEST_NAME, DIRECTIVE_NAME, STATE_DB_NAME, LOG_NAME, SPEC_NAME]
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for name in names:
                path = workspace / name
                if not path.is_file():
                    continue
                data = path.read_bytes()
                self._scan(name, data)
                zf.writestr(f"{project_id}/{name}", data)
            zf.writestr(f"{project_id}/VERIFY.txt",
                        f"Verify offline with:\n\n    metafax audit --workspace {project_id}\n\n"
                        "PROCESS_SPEC.md and PROGRESS_LOG.md are outside the BLAKE3 seal.\n")
        return buffer.getvalue()

    def export_json(self, project_id: str, kind: str) -> bytes:
        record, _ = self.certified(project_id)
        design = record["certified"]
        if kind == "metair":
            body: dict[str, Any] = {"ir_seal": design["ir_seal"], "certificate_seal": design["certificate_seal"],
                                    "metair": design["ir"]}
        else:
            body = {"ir_seal": design["ir_seal"], "family_id": design["family_id"],
                    "steps": process_flow(design["ir"], self.packs())}
        data = (json.dumps(body, indent=2) + "\n").encode("utf-8")
        self._scan(kind, data)
        return data
