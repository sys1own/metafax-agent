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
from metafax_agent.sim import tmm_affine as tmm
from metafax_agent.sim.evaluate import acoustic_stack, architecture_digest, optical_stack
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


def _counterexample_still_fails(mep: dict[str, Any], ir: MetaIR, lock: InitLock, packs: DataPacks) -> bool:
    """Replay the refuting perturbation, clipped to the candidate's own tolerance box, with one forward evaluation."""
    if ",".join(x.material for x in ir.layers) != mep["materials"]:
        return False
    if not any(t.name == mep["property"] and t.threshold == mep["threshold"] for t in lock.targets):
        return False
    target = next(t for t in lock.targets if t.name == mep["property"])
    at = float(mep["at"])
    if lock.band_lo is not None:
        lo, hi = lock.band_lo, lock.band_hi if lock.band_hi is not None else lock.band_lo
        if not (lo - 1e-9 <= at <= hi + 1e-9):
            return False
    build, nu = (acoustic_stack, 1.0) if ir.physics_domain == "ACOUSTIC" else (optical_stack, 1.0 / at)
    stack = build(ir, lock, packs, at)
    offsets = [float(v) for v in str(mep["offsets_nm"]).split(",")]
    scale = 1e-9 if ir.physics_domain == "ACOUSTIC" else 1.0
    clipped = [max(-layer.h, min(layer.h, o * scale)) for layer, o in zip(stack.layers, offsets)]
    r, t = tmm.oracle_rt(stack, nu, clipped)
    value = {"reflectance": r, "transmittance": t, "absorption": 1.0 - r - t}[target.name]
    return value < target.threshold if target.comparator == ">=" else value > target.threshold


def rule_matches(mep: dict[str, Any], ir: MetaIR, lock: InitLock, packs: DataPacks) -> bool:
    """Does this candidate still satisfy the predicate that was proven infeasible?"""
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
        return _counterexample_still_fails(mep, ir, lock, packs)
    if kind in ("bound", "regime"):
        return mep.get("architecture") == architecture_digest(ir)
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
        return {d for d, e in self.entries.items() if rule_matches(e.certificate.mep, ir, self.lock, self.packs)}

    def screen(self, ir: MetaIR, base: MetaIR | None = None) -> str | None:
        """Rung-0: the matched predicate digest (or 'duplicate:<sig>'), None when the candidate is worth checking.

        A candidate is rejected when it was already evaluated, or when it still violates every wall its base design
        violates (so the edit resolved nothing and cannot be certified).
        """
        signature = design_signature(ir)
        if signature in self.signatures:
            self.rung0_hits += 1
            return f"duplicate:{signature[:16]}"
        matched = self.matches(ir)
        if matched and (base is None or matched >= self.matches(base)):
            self.rung0_hits += 1
            return sorted(matched)[0]
        return None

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
