"""Stress findings ST-07 and ST-14: tighter enclosures earn progress, plateaus pivot, rescaled failures stop at Rung-0."""

from __future__ import annotations

import pytest

from metafax_agent.control import meta_controller as modes
from metafax_agent.control.preflight_scope import preflight
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance.bidirectional_frontier import Branch, Evaluator, distance_breakdown, seed_families
from metafax_agent.governance.design_space import apply_proposal, instantiate, tunable_parameters
from metafax_agent.governance.feedback_transducer import _probe
from metafax_agent.governance.refutation_ledger import RefutationLedger
from metafax_agent.schemas.metair import MetaIR
from metafax_agent.sim.evaluate import PhysicsReport, PropertyResult, evaluate_physics
from metafax_agent.sim.process_dag import ProcessReport, verify_process
from metafax_agent.storage.state_db import StateDB

BRAGG = "Design a TiO2/SiO2 quarter-wave Bragg mirror on fused silica with reflectance R >= 0.99 across 1450-1650 nm"
POLYMER = BRAGG + " under ±3 nm tolerance with a 450 K polymer layer. Default deposition is PECVD."
LATTICE = "A silica lattice with relative density 0.2, 45 degrees strut inclination, solid modulus 70 GPa and E* >= 6.2 GPa"
LAMINATE = "Design a thermal laminate with k_par >= 300 W/mK and k_perp <= 0.5 W/mK"
ABSORBER = "Design an acoustic absorber with sound absorption >= 0.99 across 200-2500 Hz."


@pytest.fixture(scope="module")
def packs() -> DataPacks:
    return DataPacks()


# ------------------------------------------------------------------------------ ST-07
def test_st07_a_tighter_inconclusive_enclosure_strictly_lowers_the_distance(packs):
    lock = preflight(POLYMER)
    ir = instantiate(seed_families(lock, packs)[0], lock, packs)
    feasible = ProcessReport("FEASIBLE", (), (), (), None, 300.0, 1)
    distances = []
    for bound in (0.60, 0.90, 0.98, 0.9899):
        result = PropertyResult("reflectance", ">=", 0.99, "INCONCLUSIVE", 0.995, enclosure_bound=bound)
        parts = distance_breakdown(ir, lock, packs, feasible, PhysicsReport("INCONCLUSIVE", (result,)))
        distances.append(sum(parts.values()))
    assert distances == sorted(distances, reverse=True) and len(set(distances)) == 4


def test_st07_a_thermal_mismatch_has_its_own_continuous_gap(packs):
    lock = preflight(LAMINATE).model_copy(update={"delta_t_service_k": 2000.0})
    ir = instantiate(seed_families(lock, packs)[0], lock, packs)
    gaps = []
    for delta_t in (600.0, 900.0, 2000.0):
        hot = lock.model_copy(update={"delta_t_service_k": delta_t})
        physics = evaluate_physics(ir, hot, packs)
        gaps.append(distance_breakdown(ir, hot, packs, verify_process(ir, packs), physics)["cte"])
    assert gaps[0] <= gaps[1] < gaps[2] and gaps[2] > 0.01


def test_st07_a_plateaued_family_pivots_and_the_global_window_decides_exhaustion(packs):
    lock = preflight(POLYMER)
    families = [instantiate(e, lock, packs) for e in seed_families(lock, packs)]
    branches = {ir.family_id: Branch(ir.family_id, ir.family_id, ir, status="ACTIVE_BRIDGE", distance=0.2)
                for ir in families}
    meta = modes.MetaController()
    seen, names = [], list(branches)
    for cycle in range(40):
        seen.append(meta.next_mode(branches))
        family = names[cycle % len(names)]
        branches[family].visits += 1
        meta.record(family, 0.0, False)
        if meta.exhausted(branches):
            break
    assert modes.PIVOT in seen and seen[0] == modes.BRIDGE
    assert modes.T3_WINDOW <= cycle + 1 < 40  # a multi-family search gets the whole window, then stops
    assert cycle + 1 >= 8


# ------------------------------------------------------------------------------ ST-14
def _scaled(ir: MetaIR, factor: float, drop: int = 0) -> MetaIR:
    layers = ir.layers[: len(ir.layers) - drop] if drop else ir.layers
    return ir.model_copy(update={"layers": tuple(
        x if x.role == "EXISTING" else x.model_copy(update={"thickness_nm": x.thickness_nm * factor}) for x in layers)})


def _corpus(packs):
    """Thirty rescaled or dominated variants of refuted designs, with the ledger that refuted the originals."""
    out = []

    def add(directive, variants, family=0):
        lock = preflight(directive)
        base = instantiate(seed_families(lock, packs)[family], lock, packs)
        evaluation = Evaluator(lock, packs)(base)
        assert not evaluation.certified
        ledger = RefutationLedger(StateDB(":memory:"), lock, packs)
        for cert in (evaluation.physics.certificate, evaluation.process.certificate):
            if cert is not None:
                ledger.add(cert, [s.operator_id for s in base.process], tunable_parameters(base, lock))
        ledger.remember(base)
        out.extend((ledger, base, variant(base, lock)) for variant in variants)

    add(BRAGG + ".", [lambda ir, _, f=f: _scaled(ir, f) for f in (0.97, 0.98, 0.99, 0.995, 1.005, 1.01, 1.02, 1.03)]
        + [lambda ir, _, d=d: _scaled(ir, 1.0, d) for d in (2, 4)])
    add(POLYMER, [lambda ir, _, f=f: _scaled(ir, f) for f in (0.98, 0.99, 1.01, 1.02)] + [lambda ir, _: _scaled(ir, 1.005)])
    add(LATTICE, [lambda ir, _, r=r: ir.model_copy(update={"lattice": ir.lattice.model_copy(
        update={"relative_density": r})}) for r in (0.199, 0.195, 0.19, 0.18, 0.15)])
    add(LAMINATE, [lambda ir, _, f=f: ir.model_copy(update={"laminate": ir.laminate.model_copy(
        update={"fraction_a": f})}) for f in (0.2, 0.3, 0.4, 0.6, 0.8)])
    add(ABSORBER, [lambda ir, _, f=f: _scaled(ir, f) for f in (0.98, 0.9, 0.8, 0.7, 0.6)])
    return out


def test_st14_rung0_catches_rescaled_variants_of_refuted_designs(packs):
    corpus = _corpus(packs)
    assert len(corpus) == 30
    caught = [ledger.screen(variant, base=base) is not None for ledger, base, variant in corpus]
    assert sum(caught) / len(caught) >= 0.95, [i for i, hit in enumerate(caught) if not hit]


def test_st14_rung0_never_rejects_a_certifying_design(packs):
    checked = 0
    for ledger, base, _ in _corpus(packs):
        lock = ledger.lock
        evaluate = Evaluator(lock, packs)
        moves = [{"n_pairs": n} for n in (3, 6, 10)] if base.layers and "n_pairs" in tunable_parameters(base, lock) else []
        for move in moves:
            better = apply_proposal(base, _probe("TUNE_UNIT_CELL_PARAMS", parameter_deltas=move), lock, packs)
            if evaluate(better).certified:
                checked += 1
                assert ledger.screen(better, base=base) is None
        if moves:
            continue
        for factor in (1.5, 2.0):
            if base.lattice is not None:
                better = base.model_copy(update={"lattice": base.lattice.model_copy(
                    update={"relative_density": base.lattice.relative_density * factor, "inclination_deg": 62.0})})
                if evaluate(better).certified:
                    checked += 1
                    assert ledger.screen(better, base=base) is None
    assert checked >= 5


