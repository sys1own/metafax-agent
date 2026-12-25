"""The 12 deterministic offline cases: N1-N6 refutations and P1-P6 positive controls (no LLM, no network)."""

from __future__ import annotations

import cases
import pytest

from metafax_agent.consistency.gates import evaluate_gates, layer_activity
from metafax_agent.consistency.infeasibility_prover import passivity_witness, prove_physical_infeasibility
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.schemas.certificates import (
    ChemicalIncompatibilityWitness,
    PhysicalBoundViolation,
    RegimeValidityWitness,
    ThermalBudgetConflictIIS,
    ToleranceCollapseWitness,
    load_certificate,
)
from metafax_agent.schemas.exit_codes import VERDICT_EXIT, MetafaxExitCode
from metafax_agent.sim import homogenization as hom
from metafax_agent.sim.evaluate import evaluate_physics
from metafax_agent.sim.pareto import bragg_frontier, dominates
from metafax_agent.sim.parity_32pt import run_parity
from metafax_agent.sim.process_dag import verify_process


@pytest.fixture(scope="module")
def packs() -> DataPacks:
    return DataPacks()


def _gates(ir, lock, packs, physics, process):
    return evaluate_gates(ir, lock, packs, physics, process, certificate_seal="seal", parity_delta=0.0,
                          assumptions_approved=True, design_signature=ir.seal())


def _certified(ir, lock, packs):
    physics, process = evaluate_physics(ir, lock, packs), verify_process(ir, packs)
    assert process.status == "FEASIBLE", process.certificate
    assert physics.status == "CERTIFIED", physics.certificate
    outcome = _gates(ir, lock, packs, physics, process)
    assert outcome.passed, (outcome.failed_gates, outcome.details)
    return physics


def test_n1_thermal_budget_inversion(packs) -> None:
    report = verify_process(cases.N1, packs)
    cert = report.certificate
    assert isinstance(cert, ThermalBudgetConflictIIS)
    assert (cert.hot_operator, cert.limited_material, cert.t_required_k) == ("EPI_POLYSI_1323K", "SU8", 1323)
    assert set(report.iis) == {"thermal_s0_vs_s1", "activate_e_s0", "activate_s_s1"} == set(report.mus)
    assert load_certificate(cert.model_dump(mode="json")) == cert


def test_n2_non_passive_dispersion_fit() -> None:
    eps = hom.drude_lorentz(omega=1.0, eps_inf=2.0, oscillators=[(1.5, 2.0, -0.4)])
    assert eps.imag < 0
    cert = passivity_witness("N2", [eps])
    assert isinstance(cert, PhysicalBoundViolation) and cert.bound_name == "PASSIVITY_IM_EPS"
    assert passivity_witness("ok", [hom.drude_lorentz(1.0, 2.0, [(1.5, 2.0, 0.4)])]) is None


def test_n3_subwavelength_regime_breach(packs) -> None:
    lock = cases.P2_LOCK.model_copy(update={"band_lo": 3600.0, "band_hi": 4000.0})
    assert hom.C_AIR / 4000 < 2 * 0.050
    report = evaluate_physics(cases.N3, lock, packs)
    assert isinstance(report.certificate, RegimeValidityWitness)
    assert report.certificate.ratio > report.certificate.limit


def test_n4_etch_selectivity_clash(packs) -> None:
    report = verify_process(cases.N4, packs)
    assert isinstance(report.certificate, ChemicalIncompatibilityWitness)
    assert {c.material for c in report.conflicts} >= {"FUSED_SILICA", "TiO2"}
    assert report.certificate.etchant == "HF"


def test_n5_brittle_resonance_collapse(packs) -> None:
    lock = cases.optical_lock((1370, 1760), "reflectance", 0.99, tol_rel=0.02)
    report = evaluate_physics(cases.N5, lock, packs)
    assert len(cases.N5.layers) == 30
    cert = report.certificate
    assert isinstance(cert, ToleranceCollapseWitness)
    assert cert.counterexample_value < 0.99 and cert.counterexample_offsets
    nominal = evaluate_physics(cases.N5, cases.optical_lock((1370, 1760), "reflectance", 0.99), packs)
    assert nominal.results[0].nominal >= 0.99


def test_n6_redundant_layer_fails_phi_active(packs) -> None:
    lock = cases.optical_lock((1500, 1600), "reflectance", 0.6)
    physics, process = evaluate_physics(cases.N6, lock, packs), verify_process(cases.N6, packs)
    assert physics.status == "CERTIFIED" and process.status == "FEASIBLE"
    assert layer_activity(cases.N6, lock, packs).inactive == ["layer_3_SiO2"]
    outcome = _gates(cases.N6, lock, packs, physics, process)
    assert not outcome.passed and outcome.failed_gates == ("Phi_active",)
    # a substrate-matched bottom layer of a locked N-pair stack is reported, not failed
    pairs = cases.stack_ir("pairs", [("TiO2", cases.QW_H), ("SiO2", cases.QW_L)] * 3, cases.PEALD)
    named = layer_activity(pairs, lock.model_copy(update={"n_pairs": 3}), packs)
    assert named.index_matched == ("layer_5_SiO2",) and not named.inactive
    assert layer_activity(pairs, lock, packs).inactive == ["layer_5_SiO2"]


def test_p1_antireflection_stack(packs) -> None:
    lock = cases.optical_lock((1450, 1650), "transmittance", 0.98, tol_nm=1.0)
    physics = _certified(cases.P1, lock, packs)
    assert len(cases.P1.layers) == 5 and physics.results[0].certified_bound >= 0.98


def test_p2_acoustic_absorber(packs) -> None:
    physics = _certified(cases.P2, cases.P2_LOCK, packs)
    assert 0.050 < hom.C_AIR / 1000 / 4, "absorber is thinner than a quarter wavelength"
    assert physics.results[0].certified_bound >= 0.8


def test_p3_auxetic_lattice(packs) -> None:
    physics = _certified(cases.P3, cases.P3_LOCK, packs)
    assert physics.details["poisson"] < 0 and physics.details["buckling_margin"] > 1.5


def test_p4_thermal_laminate(packs) -> None:
    physics = _certified(cases.P4, cases.P4_LOCK, packs)
    assert physics.details["anisotropy"] > 10 and physics.details["cte_strain"] <= 0.005


def test_p5_pareto_frontier_with_parity(packs) -> None:
    tools = ["PECVD_TIO2_620K", "PEALD_TIO2_343K", "IBSD_TIO2_350K"]
    front = bragg_frontier(packs, (1500, 1600), tools, seed=11)
    assert len(front) >= 4
    assert not any(dominates(a.objectives(), b.objectives()) for a in front for b in front if a is not b)
    assert max(p.worst_reflectance for p in front) > 0.97 and min(p.steps for p in front) == 2
    assert front == bragg_frontier(packs, (1500, 1600), tools, seed=11), "frontier must be deterministic"
    assert run_parity().max_delta <= 1e-11


def test_p6_definitive_infeasibility(packs) -> None:
    cert = prove_physical_infeasibility(cases.P6_LOCK, packs)
    assert cert is not None and cert.bound_name == "MILTON_CHERKAEV_PLANAR_HS_UPPER"
    assert cert.bound_value < 10 and cert.causal_scope == "GLOBAL_IRREDUCIBLE"
    assert set(cert.unsat_core) == {"bulk_upper_bound", "shear_upper_bound", "requested_stiffness"}
    # Cherkaev-Lurie-Milton invariance: shifting the solid shifts the bound by exactly the same amount
    k, g = hom.bulk_shear(70.0, 0.22)
    k_plane, lam = 70.0 / (2 * 0.78), 0.004
    k2, g2 = hom.clm_shift(k_plane, g, lam)
    e2, nu2 = 4 * k2 * g2 / (k2 + g2), (k2 - g2) / (k2 + g2)
    shifted = hom.planar_bounds(e2, nu2, 0.3)
    base = hom.planar_bounds(70.0, 0.22, 0.3)
    assert shifted["K_hi"] == pytest.approx(hom.clm_shift(base["K_hi"], base["G_hi"], lam)[0])
    assert shifted["G_hi"] == pytest.approx(hom.clm_shift(base["K_hi"], base["G_hi"], lam)[1])
    assert VERDICT_EXIT["DEFINITIVE_INFEASIBILITY_CERTIFIED"] == MetafaxExitCode.DEFINITIVE_INFEASIBILITY == 2
