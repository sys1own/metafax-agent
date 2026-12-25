"""Hand-built designs and locks for the deterministic validation suite (meta-arch section 5.2)."""

from __future__ import annotations

from metafax_agent.schemas.metair import (
    InitLock,
    LatticeSpec,
    LayerSpec,
    MetaIR,
    ProcessStep,
    PropertyTarget,
    ThermalLaminateSpec,
)

QW_H = 1550 / (4 * 2.30)
QW_L = 1550 / (4 * 1.45)


def steps(*ops: tuple[str, str, int | None]) -> tuple[ProcessStep, ...]:
    return tuple(ProcessStep(step_id=f"s{i}", operator_id=o, target=t, layer_index=ix) for i, (o, t, ix) in enumerate(ops))


def stack_ir(family: str, layers: list[tuple[str, float]], tools: dict[str, str], substrate: str = "fused_silica") -> MetaIR:
    """Layers are listed from the incident side; deposition runs from the substrate upward."""
    specs = tuple(LayerSpec(material=m, thickness_nm=d) for m, d in layers)
    process = steps(*[(tools[m], f"layer_{i}", i) for i, (m, _) in reversed(list(enumerate(layers)))])
    return MetaIR(family_id=family, family_label=family, physics_domain="OPTICAL", morphology_class="PLANAR_STACK",
                  substrate=substrate, layers=specs, process=process)


def optical_lock(band: tuple[float, float], name: str, threshold: float, *, tol_nm: float = 0.0,
                 tol_rel: float = 0.0) -> InitLock:
    return InitLock(directive_text="validation case", physics_domain="OPTICAL",
                    targets=(PropertyTarget(name=name, comparator=">=", threshold=threshold),),
                    band_lo=band[0], band_hi=band[1], tol_abs_nm=tol_nm, tol_rel=tol_rel)


PEALD = {"TiO2": "PEALD_TIO2_343K", "SiO2": "PEALD_SIO2_343K"}

# P1: five-layer broadband antireflection stack with its deposition DAG
AR_LAYERS = [("MgF2", 305.7), ("Al2O3", 27.8), ("Si3N4", 26.1), ("TiO2", 29.1), ("Al2O3", 320.3)]
AR_TOOLS = {"MgF2": "IBSD_MGF2_350K", "Al2O3": "ALD_AL2O3_423K", "Si3N4": "PECVD_SI3N4_620K", "TiO2": "IBSD_TIO2_350K"}

N1 = MetaIR(
    family_id="N1", family_label="polysilicon over SU-8", physics_domain="OPTICAL", morphology_class="PLANAR_STACK",
    substrate="silicon",
    layers=(LayerSpec(material="Si", thickness_nm=500), LayerSpec(material="SU8", thickness_nm=2000)),
    process=steps(("SPIN_COAT_SU8", "layer_1", 1), ("EPI_POLYSI_1323K", "layer_0", 0)),
)

N3 = MetaIR(
    family_id="N3", family_label="oversized Helmholtz array", physics_domain="ACOUSTIC",
    morphology_class="RESONATOR_ARRAY", substrate="fused_silica",
    layers=(LayerSpec(material="PRINTED_LABYRINTH", thickness_nm=5e7),), cell_period_mm=50.0,
    process=steps(("DLP_ACRYLATE", "layer_0", 0)),
)

N4 = MetaIR(
    family_id="N4", family_label="HF release over bare silica", physics_domain="OPTICAL",
    morphology_class="HYBRID_COMPOSITE", substrate="fused_silica",
    layers=(LayerSpec(material="TiO2", thickness_nm=QW_H), LayerSpec(material="SiO2", thickness_nm=QW_L, role="SACRIFICIAL")),
    process=steps(("PECVD_SIO2_620K", "layer_1", 1), ("PECVD_TIO2_620K", "layer_0", 0), ("WET_ETCH_HF", "layer_1", None)),
)

N5 = stack_ir("N5", [("TiO2", QW_H), ("SiO2", QW_L)] * 15, PEALD)
N6 = stack_ir("N6", [("TiO2", QW_H), ("SiO2", QW_L), ("TiO2", QW_H), ("SiO2", 100.0), ("SiO2", QW_L - 100.0),
                     ("TiO2", QW_H)], PEALD)
P1 = stack_ir("P1", AR_LAYERS, AR_TOOLS)

P2 = MetaIR(
    family_id="P2", family_label="labyrinthine absorber", physics_domain="ACOUSTIC", morphology_class="RESONATOR_ARRAY",
    substrate="fused_silica", layers=(LayerSpec(material="PRINTED_LABYRINTH", thickness_nm=5e7),), cell_period_mm=10.0,
    process=steps(("DLP_ACRYLATE", "layer_0", 0)),
)
P2_LOCK = InitLock(directive_text="P2", physics_domain="ACOUSTIC", band_lo=800, band_hi=1000, band_unit="Hz", tol_rel=0.02,
                   targets=(PropertyTarget(name="absorption", comparator=">=", threshold=0.8),))

P3 = MetaIR(
    family_id="P3", family_label="auxetic re-entrant truss", physics_domain="MECHANICAL",
    morphology_class="TRUSS_LATTICE", substrate="fused_silica",
    lattice=LatticeSpec(topology="REENTRANT", material="IPDIP", relative_density=0.2, inclination_deg=65, feature_um=5,
                        feature_tol_um=0.5, density_tol_rel=0.02),
    process=steps(("2PP_IPDIP", "lattice", None)),
)
P3_LOCK = InitLock(directive_text="P3", physics_domain="MECHANICAL",
                   targets=(PropertyTarget(name="e_star_rel", comparator=">=", threshold=0.005),))

P4 = MetaIR(
    family_id="P4", family_label="Si/SiO2 anisotropic thermal laminate", physics_domain="THERMAL",
    morphology_class="HYBRID_COMPOSITE", substrate="silicon",
    laminate=ThermalLaminateSpec(materials=("Si", "SiO2"), fractions=(0.5, 0.5), fraction_tol=0.02),
    process=steps(("PEALD_SIO2_343K", "laminate", None), ("SPUTTER_SI", "laminate", None)),
)
P4_LOCK = InitLock(
    directive_text="P4", physics_domain="THERMAL", delta_t_service_k=100, anisotropy_ratio_min=10,
    targets=(PropertyTarget(name="k_par", comparator=">=", threshold=50), PropertyTarget(name="k_perp", comparator="<=", threshold=5)),
)

P6_LOCK = InitLock(
    directive_text="planar isotropic honeycomb E* >= 10 GPa at relative density 0.3", physics_domain="MECHANICAL",
    targets=(PropertyTarget(name="e_star_gpa", comparator=">=", threshold=10.0),), isotropic=True, planar=True,
    relative_density=0.3, solid_e_gpa=70.0, solid_nu=0.22,
)
