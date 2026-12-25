"""Zero-token probe of a certified project. Refused unless the workspace audits clean."""

from __future__ import annotations

import math
from typing import Any

from metafax_agent.control.probe import probe_design
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.schemas.errors import ConfigError
from metafax_agent.service.config import ServerConfig
from metafax_agent.service.errors import ServiceError
from metafax_agent.service.evidence import Evidence
from metafax_agent.service.project_service import ProjectStore


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ServiceError(400, "BAD_REQUEST", f"{name} must be a finite number")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ServiceError(400, "BAD_REQUEST", f"{name} must be a finite number") from exc
    if not math.isfinite(out):
        raise ServiceError(400, "BAD_REQUEST", f"{name} must be a finite number")
    return out


class ProbeService:
    def __init__(self, config: ServerConfig, store: ProjectStore, evidence: Evidence) -> None:
        self.config, self.store, self.evidence = config, store, evidence

    def probe(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        record, run = self.evidence.certified(project_id)  # 422 on draft, tampered, infeasible or uncertified
        try:
            raw_settings = payload.get("settings") or {}
            if not isinstance(raw_settings, dict):
                raise ServiceError(400, "BAD_REQUEST", "settings must be an object")
            settings = {str(k): _finite_float(v, str(k)) for k, v in raw_settings.items()}
            band = payload.get("band")
            if band:
                if not isinstance(band, (list, tuple)) or len(band) != 2:
                    raise ServiceError(400, "BAD_REQUEST", "band must be a two-element [lo, hi] list")
                band = (_finite_float(band[0], "band[0]"), _finite_float(band[1], "band[1]"))
            else:
                band = None
            tol_abs, tol_rel = payload.get("tol_abs_nm"), payload.get("tol_rel")
            tol_abs = None if tol_abs in (None, "") else _finite_float(tol_abs, "tol_abs_nm")
            tol_rel = None if tol_rel in (None, "") else _finite_float(tol_rel, "tol_rel")
        except ServiceError:
            raise
        except (TypeError, ValueError, IndexError, AttributeError) as exc:
            raise ServiceError(400, "BAD_REQUEST", "probe values must be finite numbers") from exc
        try:
            report = probe_design(
                record["certified"]["ir"], run["init_lock"], DataPacks(self.config.packs_dir), settings=settings,
                operators=[str(o) for o in payload.get("operators") or []], tol_abs_nm=tol_abs, tol_rel=tol_rel,
                band=band, curves=True)
        except ConfigError as exc:
            raise ServiceError(400, "PROBE_REJECTED", str(exc)) from exc
        report["tokens_used"] = 0
        return report
