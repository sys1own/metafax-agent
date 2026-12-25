"""Zero-token probe of a certified project. Refused unless the workspace audits clean."""

from __future__ import annotations

from typing import Any

from metafax_agent.control.probe import probe_design
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.schemas.errors import ConfigError
from metafax_agent.service.config import ServerConfig
from metafax_agent.service.errors import ServiceError
from metafax_agent.service.evidence import Evidence
from metafax_agent.service.project_service import ProjectStore


class ProbeService:
    def __init__(self, config: ServerConfig, store: ProjectStore, evidence: Evidence) -> None:
        self.config, self.store, self.evidence = config, store, evidence

    def probe(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        record, run = self.evidence.certified(project_id)  # 422 on draft, tampered, infeasible or uncertified
        try:
            settings = {str(k): float(v) for k, v in (payload.get("settings") or {}).items()}
            band = payload.get("band")
            band = None if not band else (float(band[0]), float(band[1]))
            tol_abs, tol_rel = payload.get("tol_abs_nm"), payload.get("tol_rel")
            tol_abs = None if tol_abs in (None, "") else float(tol_abs)
            tol_rel = None if tol_rel in (None, "") else float(tol_rel)
        except (TypeError, ValueError, IndexError, AttributeError) as exc:
            raise ServiceError(400, "BAD_REQUEST", "probe values must be numbers") from exc
        try:
            report = probe_design(
                record["certified"]["ir"], run["init_lock"], DataPacks(self.config.packs_dir), settings=settings,
                operators=[str(o) for o in payload.get("operators") or []], tol_abs_nm=tol_abs, tol_rel=tol_rel,
                band=band, curves=True)
        except ConfigError as exc:
            raise ServiceError(400, "PROBE_REJECTED", str(exc)) from exc
        report["tokens_used"] = 0
        return report
