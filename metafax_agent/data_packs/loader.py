"""Read-only, verify-then-load access to the sealed data packs."""

from __future__ import annotations

import importlib.resources
import json
import sqlite3
from pathlib import Path
from typing import Any

from metafax_agent.data_packs.verifier import verify_data_packs
from metafax_agent.schemas.errors import ConfigError
from metafax_agent.schemas.metair import ProcessOperatorSpec


def default_packs_dir() -> Path:
    return Path(str(importlib.resources.files("metafax_agent").joinpath("data_packs")))


class DataPacks:
    """All tables are read into memory once, after the lock verifies; nothing is re-read from disk later."""

    def __init__(self, packs_dir: str | Path | None = None) -> None:
        self.root = Path(packs_dir) if packs_dir else default_packs_dir()
        self.lock_digest = verify_data_packs(self.root)
        self.optical: dict[str, list[tuple[float, float, float]]] = {}
        self.surface_class: dict[str, str] = {}
        for mid, cls in self._rows("optical_dispersion.db", "SELECT material_id, surface_class FROM materials"):
            self.surface_class[mid] = cls
        for mid, lam, n, k in self._rows("optical_dispersion.db", "SELECT material_id, wavelength_nm, n, k FROM nk ORDER BY 1, 2"):
            self.optical.setdefault(mid, []).append((lam, n, k))
        cols = ("e_gpa", "nu", "rho", "yield_mpa", "k_wmk", "cte_ppm", "t_ceiling_k")
        self.solids = {
            r[0]: dict(zip(cols, r[1:]))
            for r in self._rows("mechanical_thermal_materials.db", "SELECT * FROM materials ORDER BY 1")
        }
        jcols = ("porosity", "sigma", "alpha_inf", "lambda_um", "lambda_p_um")
        self.jca = {r[0]: dict(zip(jcols, r[1:])) for r in self._rows("acoustic_properties.db", "SELECT * FROM jca ORDER BY 1")}
        self.operators: dict[str, ProcessOperatorSpec] = {}
        for oid, spec in self._rows("fab_cleanroom_limits.db", "SELECT * FROM operators ORDER BY 1"):
            self.operators[oid] = ProcessOperatorSpec.model_validate({"operator_id": oid, **json.loads(spec)})
        self.etch_attacks: dict[str, set[str]] = {}
        for etchant, mid in self._rows("fab_cleanroom_limits.db", "SELECT * FROM etch_matrix ORDER BY 1, 2"):
            self.etch_attacks.setdefault(etchant, set()).add(mid)
        keys = ("family_id", "label", "physics_domain", "morphology_class", "property_name", "materials", "template")
        self.dags: list[dict[str, Any]] = []
        for row in self._rows("process_dags.sqlite", "SELECT * FROM dags ORDER BY family_id"):
            d = dict(zip(keys, row))
            d["materials"] = json.loads(d["materials"])
            d["template"] = json.loads(d["template"])
            self.dags.append(d)

    def _rows(self, name: str, sql: str) -> list[tuple]:
        conn = sqlite3.connect(f"file:{self.root / 'bundled' / name}?mode=ro&immutable=1", uri=True)
        try:
            return conn.execute(sql).fetchall()
        finally:
            conn.close()

    def nk(self, material: str, wavelength_nm: float) -> complex:
        table = self.optical.get(material)
        if table is None:
            raise ConfigError(f"no optical data for material '{material}'")
        if wavelength_nm <= table[0][0]:
            return complex(table[0][1], table[0][2])
        for (l0, n0, k0), (l1, n1, k1) in zip(table, table[1:]):
            if wavelength_nm <= l1:
                t = (wavelength_nm - l0) / (l1 - l0)
                return complex(n0 + t * (n1 - n0), k0 + t * (k1 - k0))
        return complex(table[-1][1], table[-1][2])

    def t_ceiling(self, material: str) -> float:
        rec = self.solids.get(material)
        return float(rec["t_ceiling_k"]) if rec else 1.0e4

    def operator(self, operator_id: str) -> ProcessOperatorSpec:
        try:
            return self.operators[operator_id]
        except KeyError as exc:
            raise ConfigError(f"operator '{operator_id}' is not allow-listed") from exc
