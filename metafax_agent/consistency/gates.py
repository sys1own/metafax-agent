"""The eight epistemic gates (frozen core) re-mapped to metamaterials, and the 4-level consistency gate."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from metafax_agent.composition.frozen_bridge import evaluate_epistemic_gates
from metafax_agent.composition.process_wiring import Quantity, WiringError, forward_state, require_compatible
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.schemas.metair import InitLock, MetaIR
from metafax_agent.sim import tmm_affine as tmm
from metafax_agent.sim.evaluate import PhysicsReport, optical_stack, thickness_excess
from metafax_agent.sim.lattice_materials import lattice_material_class, unconverted
from metafax_agent.sim.lattice_mechanics import isotropy_eligible
from metafax_agent.sim.process_dag import ProcessReport, material_id

PHI_ACTIVE_FLOOR = 1e-6


def _eigenvalues(matrix: list[list[float]]) -> list[float]:
    """Jacobi rotations on a small symmetric matrix."""
    a = [row[:] for row in matrix]
    n = len(a)
    for _ in range(100):
        p, q, off = 0, 0, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(a[i][j]) > off:
                    p, q, off = i, j, abs(a[i][j])
        if off < 1e-14:
            break
        th = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
        c, s = math.cos(th), math.sin(th)
        for k in range(n):
            akp, akq = a[k][p], a[k][q]
            a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
        for k in range(n):
            apk, aqk = a[p][k], a[q][k]
            a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
    return sorted(a[i][i] for i in range(n))


@dataclass(frozen=True)
class ActivityReport:
    gradients: dict[str, float]
    """max |dR/d(interface)| over the sampled band, per non-existing layer."""
    min_singular_value: float
    index_matched: tuple[str, ...] = ()
    """Layers index-matched to the substrate but named by the locked architecture: reported, not failed."""

    @property
    def inactive(self) -> list[str]:
        return [k for k, v in self.gradients.items() if v <= PHI_ACTIVE_FLOOR and k not in self.index_matched]


def layer_activity(ir: MetaIR, lock: InitLock, packs: DataPacks, samples: int = 7, step_nm: float = 0.5) -> ActivityReport:
    """Phi_active for layered designs: move each internal interface and demand a change in the observable."""
    if not ir.layers or ir.physics_domain not in ("OPTICAL", "RF_THZ") or lock.band_lo is None:
        return ActivityReport({}, 0.0)
    lo, hi = lock.band_lo, lock.band_hi or lock.band_lo
    lams = [lo + (hi - lo) * (i + 0.5) / samples for i in range(samples)]
    n = len(ir.layers)
    names, columns = [], []
    for j, lay in enumerate(ir.layers):
        if lay.role == "EXISTING":
            continue
        column = []
        for lam in lams:
            st = optical_stack(ir, lock, packs, lam)
            vals = []
            for sign in (1.0, -1.0):
                off = [0.0] * n
                off[j] = sign * step_nm
                if j + 1 < n:
                    off[j + 1] = -sign * step_nm
                moved = replace(st, layers=tuple(replace(x, d=x.d + o) for x, o in zip(st.layers, off)))
                vals.append(tmm.oracle_rt(moved, 1 / lam))
            r_avg = 0.5 * (vals[0][0] + vals[1][0])
            scale = max(min(r_avg, 1.0 - r_avg), 1e-6)
            column.append((vals[0][0] - vals[1][0]) / (2 * step_nm * scale))
        names.append(f"layer_{j}_{lay.material}")
        columns.append(column)
    jtj = [[sum(x * y for x, y in zip(c1, c2)) for c2 in columns] for c1 in columns]
    smallest = math.sqrt(max(_eigenvalues(jtj)[0], 0.0)) if columns else 0.0
    matched: tuple[str, ...] = ()
    if lock.n_pairs is not None:
        # a locked N-pair stack keeps its substrate-side layer even when that layer equals the substrate index
        last = ir.layers[-1]
        if abs(packs.nk(last.material, lams[0]) - packs.nk(material_id(ir.substrate), lams[0])) < 1e-9:
            matched = (f"layer_{n - 1}_{last.material}",)
    return ActivityReport({k: max(abs(v) for v in c) for k, c in zip(names, columns)}, smallest, matched)


@dataclass(frozen=True)
class GateOutcome:
    passed: bool
    failed_gates: tuple[str, ...]
    details: dict[str, str]
    consistency_level: int
    """Highest of the four compositional levels passed (0-4)."""


def _bare_substrate_value(lock: InitLock, packs: DataPacks) -> float:
    if lock.physics_domain != "OPTICAL" or lock.band_lo is None or not lock.targets:
        return 0.0
    sub = material_id(lock.substrate)
    mat = sub if sub in packs.optical else "FUSED_SILICA"
    n = packs.nk(mat, lock.band_lo).real
    r = ((1 - n) / (1 + n)) ** 2
    return r if lock.targets[0].name == "reflectance" else 1 - r


def consistency_level(ir: MetaIR, lock: InitLock, packs: DataPacks, physics: PhysicsReport, process: ProcessReport,
                      pareto_checked: bool = True) -> tuple[int, str]:
    try:  # Level 1: ports, units and constants
        if lock.tol_abs_nm and ir.layers:
            require_compatible(Quantity(lock.tol_abs_nm, "nm"), Quantity(ir.layers[0].thickness_nm, "nm"))
        if lock.process_t_max_k:
            require_compatible(Quantity(lock.process_t_max_k, "K"), Quantity(process.t_peak_k, "K"))
        _, applied = forward_state(ir, packs)
    except WiringError as exc:
        return 0, f"unit/port mismatch: {exc}"
    if ir.lattice is not None:
        allowed = lattice_material_class(lock, packs)
        if allowed is not None and ir.lattice.material not in allowed:
            return 0, f"lattice solid {ir.lattice.material} is not the locked solid"
        if unconverted(ir):
            return 0, f"printed {ir.lattice.material} has not been annealed into its solid"
    # Level 2: bounds and MILP
    if process.status != "FEASIBLE" or physics.status != "CERTIFIED":
        return 1, f"process={process.status}, physics={physics.status}"
    # Level 3: conservation and cross-module compatibility
    if applied != len(ir.process):
        return 2, f"state wiring stops after {applied}/{len(ir.process)} steps"
    for st, nu in physics.stacks:
        r, t = tmm.oracle_rt(st, nu)
        if r + t > 1 + 1e-9:
            return 2, "energy conservation violated"
    # Level 4: fidelity refinement of the frontier
    return (4, "consistent") if pareto_checked else (3, "frontier not re-verified")


def _describe(gate: str, passed: bool, context: dict) -> str:
    """What one gate established, in this project's terms. The frozen gate alone decides `passed`."""
    zero = sorted(k for k, v in context["heterologous_fluxes"].items() if abs(v) <= 1e-7)
    said = {
        "Phi_lock": ("every locked threshold, tolerance and temperature ceiling is met as stated",
                     "a locked requirement was weakened or is not met"),
        "Phi_nonvac": ("the design has a buildable structure and the requirement is not trivially true",
                       "the design is empty or the requirement is met by any design"),
        "Phi_pure": ("no unapproved empirical prior is relied on", "the empirical priors have not been approved"),
        "Phi_fid": (f"process and physics checks passed; Rust/Python parity delta {context['exact_residual']:.2e}",
                    f"process or physics check failed, or parity delta {context['exact_residual']:.2e} is too large"),
        "Phi_active": ("every functional layer affects the certified property", f"parts with no effect: {zero}"),
        "Phi_epistemic": (f"proof mode {context['proof_mode']} with a sealed certificate", "no sealed bound certificate"),
        "Phi_novel": ("the design signature is new", "the design duplicates one already certified"),
        "Phi_nontrivial": tuple([f"achieved {context['achieved_product_flux']:.4g} against "
                                 f"{context['native_baseline_product_flux']:.4g} for the bare substrate"] * 2),
    }.get(gate)
    return said[0 if passed else 1] if said else ("passed" if passed else "failed")


def evaluate_gates(
    ir: MetaIR, lock: InitLock, packs: DataPacks, physics: PhysicsReport, process: ProcessReport, *,
    certificate_seal: str, parity_delta: float, assumptions_approved: bool, design_signature: str,
    seen_signatures: set[str] | frozenset[str] = frozenset(), pareto_checked: bool = True,
) -> GateOutcome:
    observed_targets = [(r.name, r.comparator, r.threshold) for r in physics.results]
    locked_targets = [(t.name, t.comparator, t.threshold) for t in lock.targets]
    activity = layer_activity(ir, lock, packs)
    achieved = physics.results[0].nominal if physics.results else 0.0
    baseline = _bare_substrate_value(lock, packs)
    primary = lock.targets[0] if lock.targets else None
    optical_gain = lock.physics_domain == "OPTICAL" and primary is not None and primary.name == "reflectance"
    if optical_gain and primary.comparator == "<=":
        # For antireflection (R <= threshold), gain over bare substrate is reflectance reduction (1 - R > 1 - R_bare).
        achieved = 1.0 - achieved
        baseline = 1.0 - baseline
    h_scale = 1e9 if ir.physics_domain == "ACOUSTIC" else 1.0
    broken = []  # locked requirements the frozen gate has no numeric slot for
    if thickness_excess(ir, lock, packs):
        broken.append(f"total thickness exceeds {lock.total_thickness_max_mm:g} mm")
    if lock.isotropic and ir.lattice is not None and not isotropy_eligible(ir.lattice.topology, lock.planar):
        broken.append(f"{ir.lattice.topology} is not isotropic")
    tautology = (
        bool(lock.targets)
        and lock.anisotropy_ratio_min is None
        and all(
            (t.comparator == ">=" and t.threshold <= 0)
            or (t.name in ("reflectance", "transmittance", "absorption") and t.comparator == "<=" and t.threshold >= 1.0)
            for t in lock.targets
        )
    )
    context = {
        # Phi_lock: thresholds, comparators, band, tolerance box and temperature ceiling are exactly the locked ones
        "lock_mu_min": 0.0, "ver_mu_min": 0.0 if observed_targets == locked_targets and not broken else -1.0,
        "lock_prod_min": lock.tol_abs_nm,
        "ver_prod_min": min((x.h * h_scale for st, _ in physics.stacks for x in st.layers if x.h > 0), default=lock.tol_abs_nm),
        "lock_feed_max": lock.process_t_max_k or 1e9, "ver_feed_max": process.t_peak_k if lock.process_t_max_k else 1e9,
        "polytope_nonempty": bool(ir.process) and bool(ir.layers or ir.lattice or ir.laminate),
        "is_tautology": tautology,
        "enforcement_ratio": 0.0 if assumptions_approved else 1.0,
        "pass3_ok": physics.status == "CERTIFIED" and process.status == "FEASIBLE",
        "exact_residual": parity_delta,
        "rho_conv": 1.0,
        "heterologous_fluxes": {k: (v if v > PHI_ACTIVE_FLOOR else 0.0) for k, v in activity.gradients.items()
                                if k not in activity.index_matched},
        "proof_mode": "BALANCED_TREE_AFFINE_REDHEFFER" if physics.stacks else "RIGOROUS_BOUND_CHECK",
        "certificate_seal": certificate_seal,
        "cds_digest": design_signature,
        "seen_cds_digests": list(seen_signatures),
        "native_baseline_product_flux": baseline,
        "achieved_product_flux": achieved,
        "require_gain_over_baseline": optical_gain,
    }
    report = evaluate_epistemic_gates(context)
    level, why = consistency_level(ir, lock, packs, physics, process, pareto_checked)
    details = {r.gate: _describe(r.gate, r.passed, context) for r in report.results}
    if activity.inactive:
        details["Phi_active"] = f"layers with no causal effect on the observable: {activity.inactive}"
    details["consistency"] = why
    if broken:
        details["Phi_lock"] = "; ".join(broken)
    if activity.index_matched:
        details["Phi_active_note"] = (f"{list(activity.index_matched)} is index-matched to the substrate (no optical "
                                      "effect); retained because the lock names the layer count")
    return GateOutcome(report.all_passed and level == 4, tuple(report.failed_gates), details, level)
