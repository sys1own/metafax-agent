"""Refutation memory: canonical Minimal Exclusion Predicates, the zero-cost Rung-0 screen and the Rel() scorer.

Every entry is NEGATIVE_CONSTRAINT_ONLY. A predicate only excludes what its certificate actually proved: the
screen re-derives the refuting condition on the candidate without calling a solver or simulator.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance.design_space import design_signature
from metafax_agent.schemas.certificates import RefutationCertificate, load_certificate
from metafax_agent.schemas.metair import InitLock, MetaIR
from metafax_agent.sim import homogenization as hom
from metafax_agent.sim import tmm_affine as tmm
from metafax_agent.sim.evaluate import (
    MAX_CTE_STRAIN,
    TAU_QS_RESONATOR,
    acoustic_stack,
    architecture_digest,
    optical_stack,
    thickness_excess,
)
from metafax_agent.sim.lattice_mechanics import MIN_BUCKLING_MARGIN, evaluate_lattice
from metafax_agent.sim.process_dag import find_conflicts
from metafax_agent.storage.state_db import StateDB

_GAP_OF_CERT = {
    "ThermalBudgetConflictIIS": "THERMAL_CEILING_GAP",
    "ChemicalIncompatibilityWitness": "MATERIAL_INTERFACE_GAP",
    "FeatureEnvelopeViolation": "FEATURE_RESOLUTION_GAP",
    "PhysicalBoundViolation": "EFFECTIVE_PROPERTY_GAP",
    "ToleranceCollapseWitness": "TOLERANCE_MARGIN_GAP",
    "RegimeValidityWitness": "REGIME_VALIDITY_GAP",
    "MultiRootEnclosureWitness": "EFFECTIVE_PROPERTY_GAP",
}


def _counterexample_still_fails(
    mep: dict[str, Any], ir: MetaIR, lock: InitLock, packs: DataPacks,
    certificate: RefutationCertificate | None = None,
) -> bool:
    """Replay the refuting perturbation, clipped to the candidate's own tolerance box, with one forward evaluation.

    When `certificate` is provided, a continuous geometry edit that reduces the counterexample shortfall by at
    least 25% is allowed through so meaningful multi-step continuous descent is never blocked, while tiny
    rescalings and non-improving edits remain caught.
    """
    if ",".join(x.material for x in ir.layers) != mep["materials"]:
        return False
    if not any(t.name == mep["property"] and t.threshold == mep["threshold"] for t in lock.targets):
        return False
    target = next(t for t in lock.targets if t.name == mep["property"] and t.threshold == mep["threshold"])
    at = float(mep["at"])
    if lock.band_lo is not None:
        lo, hi = lock.band_lo, lock.band_hi if lock.band_hi is not None else lock.band_lo
        if not (lo - 1e-9 <= at <= hi + 1e-9):
            return False
    build, nu = (acoustic_stack, 1.0) if ir.physics_domain == "ACOUSTIC" else (optical_stack, 1.0 / at)
    stack = build(ir, lock, packs, at)
    offsets = [float(v) for v in str(mep["offsets_nm"]).split(",")]
    if len(stack.layers) != len(offsets):
        return False
    scale = 1e-9 if ir.physics_domain == "ACOUSTIC" else 1.0
    clipped = [max(-layer.h, min(layer.h, o * scale)) for layer, o in zip(stack.layers, offsets)]
    r, t = tmm.oracle_rt(stack, nu, clipped)
    value = {"reflectance": r, "transmittance": t, "absorption": 1.0 - r - t}[target.name]
    fails = value < target.threshold if target.comparator == ">=" else value > target.threshold
    if not fails:
        return False
    if certificate is not None and hasattr(certificate, "counterexample_value"):
        prev = float(certificate.counterexample_value)
        prev_short = (target.threshold - prev) if target.comparator == ">=" else (prev - target.threshold)
        cur_short = (target.threshold - value) if target.comparator == ">=" else (value - target.threshold)
        if prev_short > 1e-9 and cur_short < 0.75 * prev_short:
            # Verify the edit did not merely shift a stopband edge by making the opposite band edge worse.
            if lock.band_lo is not None and lock.band_hi is not None and lock.band_hi > lock.band_lo:
                opp = lock.band_hi if abs(at - lock.band_lo) <= abs(at - lock.band_hi) else lock.band_lo
                opp_nu = 1.0 if ir.physics_domain == "ACOUSTIC" else 1.0 / opp
                opp_st = build(ir, lock, packs, opp)
                zero = [0.0] * len(clipped)
                neg = [-o for o in clipped]
                opp_shorts = []
                for off in (zero, clipped, neg):
                    r2, t2 = tmm.oracle_rt(opp_st, opp_nu, off)
                    v2 = {"reflectance": r2, "transmittance": t2, "absorption": 1.0 - r2 - t2}[target.name]
                    opp_shorts.append((target.threshold - v2) if target.comparator == ">=" else (v2 - target.threshold))
                if max(opp_shorts) >= prev_short - 1e-9:
                    return True
            return False
    return True


def _dominated_at_point(cert: RefutationCertificate, ir: MetaIR, lock: InitLock, packs: DataPacks) -> bool:
    """A re-shaped stack that the same perturbation breaks at least as badly: a counterexample of its own.

    One forward evaluation of the candidate itself inside its own tolerance box, so it can never reject a design
    that certifies; adding layers or meaningfully improving on the recorded counterexample is allowed through.
    """
    mep = cert.mep
    target = next((t for t in lock.targets if t.name == mep["property"] and t.threshold == mep["threshold"]), None)
    if target is None or not ir.layers or lock.band_lo is None or ir.physics_domain not in ("OPTICAL", "ACOUSTIC"):
        return False
    offsets = [float(v) for v in str(mep["offsets_nm"]).split(",")]
    if len(ir.layers) > len(offsets):
        return False
    at, hi = float(mep["at"]), lock.band_hi if lock.band_hi is not None else lock.band_lo
    if not (lock.band_lo - 1e-9 <= at <= hi + 1e-9):
        return False
    build, nu = (acoustic_stack, 1.0) if ir.physics_domain == "ACOUSTIC" else (optical_stack, 1.0 / at)
    stack = build(ir, lock, packs, at)
    scale = 1e-9 if ir.physics_domain == "ACOUSTIC" else 1.0
    moved = [max(-x.h, min(x.h, offsets[i % len(offsets)] * scale)) for i, x in enumerate(stack.layers)]
    r, t = tmm.oracle_rt(stack, nu, moved)
    value = {"reflectance": r, "transmittance": t, "absorption": 1.0 - r - t}[target.name]
    if target.comparator == ">=":
        return value < target.threshold and value <= cert.counterexample_value + 1e-9
    return value > target.threshold and value >= cert.counterexample_value - 1e-9


def _laminate_strain(ir: MetaIR, lock: InitLock, packs: DataPacks) -> float:
    lam = ir.laminate
    a, b = (packs.solids[m] for m in lam.materials)
    delta_t = lock.delta_t_service_k if lock.delta_t_service_k is not None else lam.delta_t_service_k
    return abs(a["cte_ppm"] - b["cte_ppm"]) * 1e-6 * delta_t


def _still_outside_bound(cert: RefutationCertificate, ir: MetaIR, lock: InitLock, packs: DataPacks) -> bool:
    """Closed-form rechecks of an analytical wall on a re-proportioned design (no solver, no simulator)."""
    name = getattr(cert, "bound_name", "") or getattr(cert, "ratio_name", "")
    if name == "TOTAL_THICKNESS_CAP":
        return thickness_excess(ir, lock, packs) > 0
    if name == "a_over_lambda":
        hi = lock.band_hi if lock.band_hi is not None else lock.band_lo
        return ir.cell_period_mm is not None and ir.cell_period_mm * 1e-3 * hi / hom.C_AIR > TAU_QS_RESONATOR
    if ir.laminate is not None:
        if name == "CTE_MISMATCH_STRAIN":
            return _laminate_strain(ir, lock, packs) > MAX_CTE_STRAIN
        if name == "WIENER_LAMINATE":
            ks = [packs.solids[m]["k_wmk"] for m in ir.laminate.materials]
            par, perp = hom.laminate_conductivity(ks, list(ir.laminate.fractions))
            for target in lock.targets:
                value = par if target.name == "k_par" else perp
                if target.threshold != cert.requested_value:
                    continue
                if target.comparator == ">=" and value < target.threshold and value <= cert.bound_value + 1e-9:
                    return True
                if target.comparator != ">=" and value > target.threshold and value >= cert.bound_value - 1e-9:
                    return True
        return False
    lat = ir.lattice
    if lat is None:
        return False
    if name == "DENSITY_CEILING":
        return lock.relative_density_max is not None and lat.relative_density > lock.relative_density_max + 1e-12
    if name == "TOPOLOGY_STIFFNESS_CLOSURE" and ir.family_id == cert.family_id:
        solid = packs.solids.get(lat.material, {})
        e_s = lock.solid_e_gpa or solid.get("e_gpa")
        for target in lock.targets:
            if target.comparator != ">=" or target.threshold != cert.requested_value:
                continue
            scale = e_s if target.name == "e_star_gpa" else 1.0
            if scale is None:
                return False
            value = evaluate_lattice(lat.topology, lat.relative_density, lat.inclination_deg).e_rel * scale
            return value < target.threshold and value <= cert.bound_value * (1 + 1e-9)
    if name == "EULER_BUCKLING_MARGIN":
        margin = evaluate_lattice(lat.topology, lat.relative_density, lat.inclination_deg).buckling_margin
        return margin < MIN_BUCKLING_MARGIN and margin <= cert.bound_value + 1e-9 and ir.family_id == cert.family_id
    return False


def rule_matches(
    mep: dict[str, Any], ir: MetaIR, lock: InitLock, packs: DataPacks, certificate: RefutationCertificate | None = None,
) -> bool:
    """Does this candidate still satisfy the predicate that was proven infeasible?

    With the certificate, rescaled and dominated variants of the refuted design are recognised too.
    """
    kind = mep.get("kind")
    if kind == "duplicate":
        return mep["signature"] == design_signature(ir)
    if kind in ("thermal", "chemistry"):
        return any(c.kind == kind and c.operator_id == mep["operator"] and c.material == mep["material_below"]
                   for c in find_conflicts(ir, packs, process_t_max_k=lock.process_t_max_k))
    if kind in ("feature", "overhang", "tolerance") and "operator" in mep:
        return any(c.kind == kind and c.operator_id == mep["operator"]
                   and (c.required >= mep["required"] if kind == "overhang" else c.required <= mep["required"])
                   for c in find_conflicts(ir, packs, process_t_max_k=lock.process_t_max_k))
    if kind == "tolerance" and "offsets_nm" in mep:
        return _counterexample_still_fails(mep, ir, lock, packs, certificate) or (
            certificate is not None and _dominated_at_point(certificate, ir, lock, packs))
    if kind in ("bound", "regime"):
        return mep.get("architecture") == architecture_digest(ir) or (
            certificate is not None and _still_outside_bound(certificate, ir, lock, packs))
    return False


@dataclass(frozen=True)
class LedgerEntry:
    certificate: RefutationCertificate
    operators: tuple[str, ...]
    params: dict[str, float]

    @property
    def gap_type(self) -> str:
        return _GAP_OF_CERT[self.certificate.cert_kind]


def relevance(entry: LedgerEntry, family_id: str, operators: Iterable[str], gap: str, params: dict[str, float]) -> float:
    """Rel(c, s_F, s_R) = 0.35 I[fam] + 0.30 |ops∩|/|ops(c)| + 0.20 I[gap] + 0.15 IoU(params)."""
    ops = set(entry.operators)
    shared = set(entry.params) & set(params)
    iou = 0.0
    if shared:
        ratios = []
        for key in shared:
            a, b = abs(entry.params[key]), abs(params[key])
            ratios.append(min(a, b) / max(a, b) if max(a, b) > 0 else 1.0)
        iou = sum(ratios) / len(set(entry.params) | set(params))
    return (0.35 * (entry.certificate.family_id == family_id) + 0.30 * len(ops & set(operators)) / max(1, len(ops))
            + 0.20 * (entry.gap_type == gap) + 0.15 * iou)


class RefutationLedger:
    def __init__(self, db: StateDB, lock: InitLock, packs: DataPacks) -> None:
        self.db = db
        self.lock = lock
        self.packs = packs
        self.entries: dict[str, LedgerEntry] = {}
        self.signatures: set[str] = set()
        self.rung0_hits = 0
        for row in db.list_refutations():
            payload = row["payload"]
            cert = load_certificate(payload["certificate"])
            self.entries[cert.mep_digest] = LedgerEntry(cert, tuple(payload["operators"]), dict(payload["params"]))

    def add(self, cert: RefutationCertificate, operators: Iterable[str] = (), params: dict[str, float] | None = None) -> bool:
        """Record a certificate once per predicate. Returns True when the predicate is new."""
        digest = cert.mep_digest
        if digest in self.entries:
            return False
        entry = LedgerEntry(cert, tuple(sorted(set(operators))), dict(params or {}))
        self.entries[digest] = entry
        self.db.record_refutation(
            digest, cert.cert_kind, cert.causal_scope, cert.family_id, int(cert.TAG),
            {"certificate": cert.model_dump(mode="json"), "operators": list(entry.operators), "params": entry.params},
        )
        return True

    def remember(self, ir: MetaIR) -> None:
        self.signatures.add(design_signature(ir))

    def matches(self, ir: MetaIR) -> set[str]:
        """Digests of every refuted predicate the candidate still satisfies (no solver, no simulator)."""
        return {d for d, e in self.entries.items()
                if rule_matches(e.certificate.mep, ir, self.lock, self.packs, e.certificate)}

    def screen(self, ir: MetaIR, base: MetaIR | None = None) -> str | None:
        """Rung-0: the matched predicate digest (or 'duplicate:<sig>'), None when the candidate is worth checking.

        A candidate is rejected when it was already evaluated, or when it still violates every wall its base design
        violates (so the edit resolved nothing and cannot be certified). Moving to strictly tighter deposition tools
        without adding a wall is not rejected: it is the first half of a two-step repair.
        """
        signature = design_signature(ir)
        if signature in self.signatures:
            self.rung0_hits += 1
            return f"duplicate:{signature[:16]}"
        matched = self.matches(ir)
        walls = self.matches(base) if matched and base is not None else set()
        if matched and (base is None or (matched >= walls and not (matched <= walls and self._tightens(ir, base)))):
            self.rung0_hits += 1
            return sorted(matched)[0]
        return None

    def _tightens(self, ir: MetaIR, base: MetaIR) -> bool:
        """The same stack on tools whose thickness tolerance is no looser anywhere and strictly tighter somewhere."""
        if [(x.material, x.thickness_nm) for x in ir.layers] != [(x.material, x.thickness_nm) for x in base.layers]:
            return False
        tools = [{s.layer_index: self.packs.operator(s.operator_id).thickness_tol_nm
                  for s in design.process if s.layer_index is not None} for design in (ir, base)]
        new, old = tools
        return (new.keys() == old.keys() and all(new[k] <= old[k] for k in new)
                and any(new[k] < old[k] for k in new))

    def family_refutations(self, family_id: str) -> int:
        return sum(1 for e in self.entries.values() if e.certificate.family_id == family_id)

    def top_global(self, limit: int = 12) -> list[LedgerEntry]:
        order = {"GLOBAL_IRREDUCIBLE": 0, "SUBSPACE_EXCLUDED": 1, "LOCAL_REPAIRABLE": 2}
        ranked = sorted(self.entries.values(), key=lambda e: (
            order[e.certificate.causal_scope], -e.certificate.pruned_volume_fraction, e.certificate.family_id,
            e.certificate.mep_digest))
        return ranked[:limit]

    def local(
        self, family_id: str, operators: Iterable[str], gap: str, params: dict[str, float], k: int = 5,
        min_rel: float = 0.25,
    ) -> list[tuple[float, LedgerEntry]]:
        operators = tuple(operators)
        scored = [(relevance(e, family_id, operators, gap, params), e) for e in self.entries.values()]
        scored = [(s, e) for s, e in scored if s >= min_rel]
        return sorted(scored, key=lambda p: (-p[0], p[1].certificate.mep_digest))[:k]
