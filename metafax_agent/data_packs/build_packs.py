"""Deterministic builder for the bundled data packs.

Every value here is a curated *prototype prior* (textbook or literature-order magnitude), not a measured datasheet
value. Anything read from these packs is listed in the run's assumptions_ledger and needs explicit approval.
Rebuild with `python -m metafax_agent.data_packs.build_packs`.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from metafax_agent.storage.sealing import SealTag, seal_bytes

BUNDLED = Path(__file__).resolve().parent / "bundled"
LOCK_PATH = Path(__file__).resolve().parent / "DATA_PACKS.lock"

# material_id: (surface_class, n, k, visible_n)
OPTICAL = {
    "AIR": ("GAS", 1.0, 0.0, 1.0),
    "TiO2": ("OXIDE_TIO2", 2.30, 0.0, 2.45),
    "SiO2": ("OXIDE_SIO2", 1.45, 0.0, 1.46),
    "FUSED_SILICA": ("FUSED_SILICA", 1.45, 0.0, 1.46),
    "Al2O3": ("OXIDE_AL2O3", 1.65, 0.0, 1.77),
    "Si3N4": ("NITRIDE", 2.00, 0.0, 2.05),
    "Si": ("SILICON", 3.48, 0.0, 4.0),
    "MgF2": ("FLUORIDE", 1.37, 0.0, 1.38),
    "OPTICAL_POLYMER": ("POLYMER_OPTICAL", 1.50, 0.0, 1.52),
    "POLYIMIDE_PI2611": ("POLYIMIDE", 1.70, 0.0, 1.78),
    "Al": ("METAL_AL", 1.44, 16.0, 0.9),
}

# material_id: (E_GPa, nu, rho_kg_m3, yield_MPa, k_W_mK, cte_ppm_K, t_ceiling_K)
SOLIDS = {
    "FUSED_SILICA": (70.0, 0.22, 2200, 1100, 1.38, 0.55, 1300),
    "SiO2": (70.0, 0.22, 2200, 1000, 1.40, 0.55, 1300),
    "TiO2": (230.0, 0.27, 4200, 1000, 8.5, 9.0, 1500),
    "Al2O3": (370.0, 0.22, 3950, 2000, 30.0, 7.0, 2000),
    "Si3N4": (250.0, 0.27, 3200, 2000, 20.0, 3.2, 1600),
    "Si": (169.0, 0.22, 2330, 3000, 148.0, 2.6, 1400),
    "MgF2": (138.0, 0.27, 3180, 50, 11.0, 9.0, 800),
    "Al": (70.0, 0.33, 2700, 100, 237.0, 23.0, 700),
    "COPPER": (120.0, 0.34, 8960, 250, 400.0, 17.0, 900),
    "PDMS": (0.002, 0.49, 970, 5, 0.15, 310.0, 480),
    "OPTICAL_POLYMER": (3.0, 0.35, 1200, 70, 0.2, 60.0, 450),
    "POLYIMIDE_PI2611": (8.5, 0.35, 1400, 350, 0.3, 3.0, 623),
    "SU8": (4.0, 0.22, 1190, 60, 0.3, 52.0, 423),
    "ACRYLATE": (2.5, 0.35, 1180, 60, 0.2, 80.0, 393),
    "IPDIP": (4.0, 0.35, 1200, 80, 0.2, 60.0, 500),
    "POSS_SILICA": (70.0, 0.22, 2200, 1000, 1.38, 0.55, 1300),
}

# material_id: (porosity, flow_resistivity_Pa_s_m2, tortuosity, viscous_length_um, thermal_length_um)
JCA = {
    "PRINTED_LABYRINTH": (0.85, 6000.0, 3.2, 300.0, 600.0),
    "PRINTED_GYROID": (0.80, 12000.0, 1.6, 150.0, 300.0),
    "MELAMINE_FOAM": (0.99, 10900.0, 1.02, 128.0, 204.0),
    "POLYURETHANE_FOAM": (0.97, 30000.0, 1.20, 60.0, 150.0),
}


def _op(op_class: str, material: str | None = None, t: float = 300.0, **kw: object) -> dict:
    return {"op_class": op_class, "deposits_material": material, "t_process_k": t, **kw}


OPERATORS: dict[str, dict] = {
    "PECVD_TIO2_620K": _op("DEPOSITION", "TiO2", 620, thickness_tol_nm=3.0),
    "PECVD_SIO2_620K": _op("DEPOSITION", "SiO2", 620, thickness_tol_nm=3.0),
    "PECVD_SI3N4_620K": _op("DEPOSITION", "Si3N4", 620, thickness_tol_nm=3.0),
    "PECVD_AL2O3_620K": _op("DEPOSITION", "Al2O3", 620, thickness_tol_nm=3.0),
    "PEALD_TIO2_343K": _op("DEPOSITION", "TiO2", 343, thickness_tol_nm=0.5, conformal=True),
    "PEALD_SIO2_343K": _op("DEPOSITION", "SiO2", 343, thickness_tol_nm=0.5, conformal=True),
    "PEALD_AL2O3_343K": _op("DEPOSITION", "Al2O3", 343, thickness_tol_nm=0.5, conformal=True),
    "IBSD_TIO2_350K": _op("DEPOSITION", "TiO2", 350, thickness_tol_nm=1.0),
    "IBSD_SIO2_350K": _op("DEPOSITION", "SiO2", 350, thickness_tol_nm=1.0),
    "IBSD_MGF2_350K": _op("DEPOSITION", "MgF2", 350, thickness_tol_nm=1.0),
    "ALD_AL2O3_423K": _op("DEPOSITION", "Al2O3", 423, thickness_tol_nm=0.2, conformal=True),
    "ALD_TIO2_423K": _op("DEPOSITION", "TiO2", 423, thickness_tol_nm=0.2, conformal=True),
    "ALD_AL2O3_343K": _op("DEPOSITION", "Al2O3", 343, thickness_tol_nm=0.3, conformal=True),
    "SPUTTER_AL": _op("DEPOSITION", "Al", 320, thickness_tol_nm=5.0),
    "SPUTTER_SI": _op("DEPOSITION", "Si", 500, thickness_tol_nm=3.0),
    "SPUTTER_CU": _op("DEPOSITION", "COPPER", 320, thickness_tol_nm=50.0),
    "SPIN_COAT_PDMS": _op("COATING", "PDMS", 353, thickness_tol_rel=0.02),
    "EPI_POLYSI_1323K": _op("DEPOSITION", "Si", 1323, thickness_tol_nm=10.0),
    "ANNEAL_STRESS_RELIEF_1323K": _op("ANNEAL", None, 1323),
    "ANNEAL_POSS_923K": _op("ANNEAL", None, 923),
    "SPIN_COAT_POLYMER": _op("COATING", "OPTICAL_POLYMER", 393, thickness_tol_nm=5.0),
    "SPIN_COAT_POLYIMIDE": _op("COATING", "POLYIMIDE_PI2611", 623, thickness_tol_nm=10.0),
    "SPIN_COAT_SU8": _op("COATING", "SU8", 368, thickness_tol_nm=50.0),
    "OPT_LITHO_IPAL": _op("PATTERNING", None, 388, d_min_nm=500.0, overhang_deg=0.0, aspect_ratio_limit=5.0, feature_tol_nm=50.0),
    "EBL_PMMA": _op("PATTERNING", None, 453, d_min_nm=10.0, overhang_deg=0.0, aspect_ratio_limit=8.0, feature_tol_nm=2.0),
    "DLP_ACRYLATE": _op("PATTERNING", "ACRYLATE", 313, d_min_nm=50000.0, overhang_deg=45.0, aspect_ratio_limit=20.0, feature_tol_nm=5000.0),
    "2PP_IPDIP": _op("PATTERNING", "IPDIP", 313, d_min_nm=500.0, overhang_deg=90.0, aspect_ratio_limit=20.0, feature_tol_nm=100.0),
    "2GL_POSS": _op("PATTERNING", "POSS_SILICA", 313, d_min_nm=1000.0, overhang_deg=90.0, aspect_ratio_limit=30.0, feature_tol_nm=100.0),
    "DRIE_BOSCH": _op("ETCH", None, 320, etchants=["SF6_PLASMA"], d_min_nm=1000.0, aspect_ratio_limit=30.0, feature_tol_nm=100.0),
    "WET_ETCH_HF": _op("RELEASE", None, 300, etchants=["HF"]),
    "O2_PLASMA_ASH": _op("ETCH", None, 350, etchants=["O2_PLASMA"]),
    "XEF2_RELEASE": _op("RELEASE", None, 300, etchants=["XEF2"]),
}

# etchant -> materials it attacks (selectivity below 1)
ETCH_ATTACKS = {
    "HF": ["SiO2", "FUSED_SILICA", "Al", "TiO2", "Al2O3", "Si3N4", "POSS_SILICA"],
    "SF6_PLASMA": ["Si", "Si3N4", "SiO2", "FUSED_SILICA"],
    "O2_PLASMA": ["OPTICAL_POLYMER", "ACRYLATE", "IPDIP", "SU8", "POLYIMIDE_PI2611", "PDMS"],
    "XEF2": ["Si", "COPPER"],
}


def _bragg(pairs: int, order: int, tool: str) -> dict:
    return {"kind": "bragg", "pairs": pairs, "order": order, "high": "TiO2", "low": "SiO2", "toolchain": tool}


# Reference fabrication DAG corpus (Reverse Engine A) and analytical architecture catalog (Stage 1B).
DAGS = [
    ("FAM-OPT-01", "High-order resonant Bragg (3-quarter-wave TiO2/SiO2)", "OPTICAL", "PLANAR_STACK", "reflectance",
     ["SiO2", "TiO2"], _bragg(5, 3, "PECVD")),
    ("FAM-OPT-02", "Air-gap Al mirror with sacrificial SiO2 release", "OPTICAL", "HYBRID_COMPOSITE", "reflectance",
     ["Al", "SiO2", "TiO2"], {"kind": "airgap_al", "toolchain": "PECVD"}),
    ("FAM-OPT-03", "Quarter-wave Bragg (TiO2/SiO2)", "OPTICAL", "PLANAR_STACK", "reflectance",
     ["SiO2", "TiO2"], _bragg(5, 1, "PECVD")),
    ("FAM-OPT-04", "Quarter-wave antireflection stack", "OPTICAL", "PLANAR_STACK", "transmittance",
     ["MgF2", "Al2O3"], {"kind": "antireflection", "toolchain": "IBSD"}),
    ("FAM-MECH-01", "Pyramidal inclined-strut truss lattice", "MECHANICAL", "TRUSS_LATTICE", "e_star_rel",
     ["ACRYLATE"], {"kind": "lattice", "topology": "PYRAMIDAL", "relative_density": 0.14, "inclination_deg": 62.0,
                    "feature_um": 50.0, "toolchain": "DLP_ACRYLATE"}),
    ("FAM-MECH-02", "Gyroid TPMS shell lattice", "MECHANICAL", "TPMS_SHELL", "e_star_rel",
     ["ACRYLATE"], {"kind": "lattice", "topology": "GYROID_TPMS", "relative_density": 0.15, "inclination_deg": 45.0,
                    "feature_um": 50.0, "toolchain": "DLP_ACRYLATE"}),
    ("FAM-MECH-03", "Octet-truss lattice", "MECHANICAL", "TRUSS_LATTICE", "e_star_rel",
     ["ACRYLATE"], {"kind": "lattice", "topology": "OCTET", "relative_density": 0.15, "inclination_deg": 45.0,
                    "feature_um": 50.0, "toolchain": "DLP_ACRYLATE"}),
    ("FAM-ACO-01", "Printed labyrinthine channel absorber", "ACOUSTIC", "RESONATOR_ARRAY", "absorption",
     ["PRINTED_LABYRINTH"], {"kind": "acoustic", "material": "PRINTED_LABYRINTH", "thickness_mm": 50.0, "toolchain": "DLP_ACRYLATE"}),
    ("FAM-ACO-02", "Printed gyroid porous absorber", "ACOUSTIC", "GRADED_POROUS", "absorption",
     ["PRINTED_GYROID"], {"kind": "acoustic", "material": "PRINTED_GYROID", "thickness_mm": 50.0, "toolchain": "DLP_ACRYLATE"}),
    ("FAM-THM-01", "Copper/PDMS anisotropic thermal laminate", "THERMAL", "HYBRID_COMPOSITE", "k_par",
     ["COPPER", "PDMS"], {"kind": "laminate", "materials": ["COPPER", "PDMS"], "fractions": [0.5, 0.5], "toolchain": "LAMINATE"}),
]


def _fresh(path: Path, script: str) -> sqlite3.Connection:
    path.unlink(missing_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA page_size = 4096")
    conn.executescript(script)
    return conn


def _finish(conn: sqlite3.Connection) -> None:
    conn.commit()
    conn.execute("VACUUM")
    conn.close()


def build() -> None:
    BUNDLED.mkdir(parents=True, exist_ok=True)
    c = _fresh(BUNDLED / "optical_dispersion.db",
               "CREATE TABLE materials(material_id TEXT PRIMARY KEY, surface_class TEXT);"
               "CREATE TABLE nk(material_id TEXT, wavelength_nm REAL, n REAL, k REAL);")
    for mid, (cls, n, k, nvis) in sorted(OPTICAL.items()):
        c.execute("INSERT INTO materials VALUES (?,?)", (mid, cls))
        for lam, val in ((400.0, nvis), (800.0, round((n + nvis) / 2, 4)), (1200.0, n), (2000.0, n)):
            c.execute("INSERT INTO nk VALUES (?,?,?,?)", (mid, lam, val, k))
    _finish(c)

    c = _fresh(BUNDLED / "mechanical_thermal_materials.db",
               "CREATE TABLE materials(material_id TEXT PRIMARY KEY, e_gpa REAL, nu REAL, rho REAL, yield_mpa REAL,"
               " k_wmk REAL, cte_ppm REAL, t_ceiling_k REAL);")
    for mid, row in sorted(SOLIDS.items()):
        c.execute("INSERT INTO materials VALUES (?,?,?,?,?,?,?,?)", (mid, *row))
    _finish(c)

    c = _fresh(BUNDLED / "acoustic_properties.db",
               "CREATE TABLE jca(material_id TEXT PRIMARY KEY, porosity REAL, sigma REAL, alpha_inf REAL,"
               " lambda_um REAL, lambda_p_um REAL);")
    for mid, row in sorted(JCA.items()):
        c.execute("INSERT INTO jca VALUES (?,?,?,?,?,?)", (mid, *row))
    _finish(c)

    c = _fresh(BUNDLED / "fab_cleanroom_limits.db",
               "CREATE TABLE operators(operator_id TEXT PRIMARY KEY, spec_json TEXT);"
               "CREATE TABLE etch_matrix(etchant TEXT, material_id TEXT);")
    for oid, spec in sorted(OPERATORS.items()):
        c.execute("INSERT INTO operators VALUES (?,?)", (oid, json.dumps(spec, sort_keys=True)))
    for etchant, mats in sorted(ETCH_ATTACKS.items()):
        for m in sorted(mats):
            c.execute("INSERT INTO etch_matrix VALUES (?,?)", (etchant, m))
    _finish(c)

    c = _fresh(BUNDLED / "process_dags.sqlite",
               "CREATE TABLE dags(family_id TEXT PRIMARY KEY, label TEXT, physics_domain TEXT, morphology_class TEXT,"
               " property_name TEXT, materials_json TEXT, template_json TEXT);")
    for fam, label, dom, morph, prop, mats, template in DAGS:
        c.execute("INSERT INTO dags VALUES (?,?,?,?,?,?,?)",
                  (fam, label, dom, morph, prop, json.dumps(sorted(mats)), json.dumps(template, sort_keys=True)))
    _finish(c)
    write_lock()


def write_lock() -> None:
    packs = []
    for path in sorted(BUNDLED.iterdir()):
        packs.append({"pack_id": path.stem, "rel_path": f"bundled/{path.name}",
                      "blake3": seal_bytes(SealTag.DATA_PACK_LOCK, path.read_bytes())})
    aggregate = seal_bytes(SealTag.DATA_PACK_LOCK, "\n".join(f"{p['pack_id']}:{p['blake3']}" for p in packs).encode())
    lock = {"schema": "metafax.data_packs_lock.v1", "packs": packs, "aggregate_blake3": aggregate}
    LOCK_PATH.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build()
    print(f"built {BUNDLED}")
