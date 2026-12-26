"""TOLERANCE_INTERVAL_CERT wrapped around the physics archetypes: one report per candidate design."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.schemas.certificates import (
    PhysicalBoundViolation,
    RefutationCertificate,
    RegimeValidityWitness,
    ToleranceCollapseWitness,
)
from metafax_agent.schemas.errors import ConfigError
from metafax_agent.schemas.metair import InitLock, MetaIR, PropertyTarget
from metafax_agent.schemas.search import DirectionalSensitivity
from metafax_agent.sim import homogenization as hom
from metafax_agent.sim import runtime_bridge as native
from metafax_agent.sim import tmm_affine as tmm
from metafax_agent.sim.lattice_mechanics import (
    MAX_SLENDERNESS,
    MIN_BUCKLING_MARGIN,
    SYMMETRY,
    evaluate_lattice,
    isotropy_eligible,
)
from metafax_agent.sim.process_dag import material_id
from metafax_agent.storage.sealing import SealTag, seal_jcs

TAU_QS_RESONATOR = 0.25
"""Quasi-static limit a/lambda for equivalent-fluid acoustic cells (conservative)."""
MAX_CTE_STRAIN = 0.005
SUB_BAND_NM = 4.0
PROP_CODE = {"reflectance": "R", "transmittance": "T", "absorption": "A"}
GAP_SAMPLES = 9
ACOUSTIC_POINTS = 21


@dataclass(frozen=True)
class PropertyResult:
    name: str
    comparator: str
    threshold: float
    status: str
    nominal: float
    certified_bound: float | None = None
    first_order: tuple[float, float] | None = None
    """Gate N-AFFINE first-order enclosure at the worst sample."""
    depth_used: int = 0
    at: float | None = None
    enclosure_bound: float | None = None
    """For an INCONCLUSIVE result: the worst bound the enclosure does give at the sampled points."""

    @property
    def margin_rel(self) -> float:
        value = self.certified_bound if self.certified_bound is not None else self.nominal
        sign = 1.0 if self.comparator == ">=" else -1.0
        return sign * (value - self.threshold) / max(abs(self.threshold), 1e-12)


@dataclass(frozen=True)
class PhysicsReport:
    status: str
    """CERTIFIED | REFUTED | INCONCLUSIVE"""
    results: tuple[PropertyResult, ...] = ()
    certificate: RefutationCertificate | None = None
    sensitivities: tuple[DirectionalSensitivity, ...] = ()
    regime_flags: tuple[str, ...] = ()
    stacks: tuple[tuple[tmm.Stack, float], ...] = ()
    """(stack, wavenumber) sample points re-checked by the parity gate."""
    details: dict = field(default_factory=dict)

    @property
    def tol_margin_rel(self) -> float:
        return min((r.margin_rel for r in self.results), default=-1.0)


def architecture_digest(ir: MetaIR) -> str:
    """Name- and id-free digest of the physical design (used by minimal exclusion predicates)."""
    payload = {
        "domain": ir.physics_domain,
        "layers": [[x.material, round(x.thickness_nm, 2)] for x in ir.layers],
        "lattice": ir.lattice.model_dump(mode="json") if ir.lattice else None,
        "laminate": ir.laminate.model_dump(mode="json") if ir.laminate else None,
        "substrate": material_id(ir.substrate),
    }
    return seal_jcs(SealTag.METAIR, payload)[:24]


def tolerance_mep(ir: MetaIR, target: PropertyTarget, offsets_nm: list[float], at: float) -> dict[str, str | float]:
    """The failing perturbation itself: any design it still breaks (inside its own box) is refuted too."""
    return {
        "kind": "tolerance", "architecture": architecture_digest(ir), "property": target.name,
        "threshold": target.threshold, "materials": ",".join(x.material for x in ir.layers),
        "offsets_nm": ",".join(f"{o:.6f}" for o in offsets_nm), "at": at,
    }


def _bound_violation(ir: MetaIR, name: str, bound: float, requested: float, unit: str, brief: str, **details: float):
    return PhysicalBoundViolation(
        family_id=ir.family_id, causal_scope="SUBSPACE_EXCLUDED", minimal_conflict_ids=(name,),
        bound_name=name, bound_value=bound, requested_value=requested, unit=unit, bound_details=details,
        causal_brief=brief[:420], mep={"kind": "bound", "bound": name, "architecture": architecture_digest(ir)},
    )


def _open_bound(samples: list[tuple[tmm.Stack, float]], code: str, at_least: bool) -> float:
    """The worst side of the tolerance enclosure over the sample points: how far an undecided claim is from proven."""
    worst = 1.0 if at_least else 0.0
    lines, taylor = [], []
    for st, nu in samples:
        if tmm.polar_applicable(st):
            lines.append(f"POL {st.encode()} {nu!r} {nu!r}")
            taylor.append(False)
        else:
            lines.append(f"TAY {st.encode()} {nu!r} 0.0")
            taylor.append(True)
    for (st, _), is_taylor, line in zip(samples, taylor, native.run(lines)):
        if line == "STRADDLE":
            low, high = 0.0, 1.0
        else:
            v = [float(x) for x in line.split()]
            if is_taylor:
                bounds = tmm.Bounds((v[0], v[1]), (v[2], v[3]), [])
            else:
                bounds = tmm.Bounds((v[0], v[1]), (1 - v[1], 1 - v[0]), [])
            if code == "A" and not is_taylor:
                low, high = 0.0, 0.0
            else:
                low, high = tmm.clip_property(code, bounds)
        worst = min(worst, low) if at_least else max(worst, high)
    return worst


def layer_tolerances(ir: MetaIR, lock: InitLock, packs: DataPacks) -> list[float]:
    tool: dict[int, tuple[float, float]] = {}
    for step in ir.process:
        if step.layer_index is not None:
            op = packs.operator(step.operator_id)
            tool[step.layer_index] = (op.thickness_tol_nm, op.thickness_tol_rel)
    out = []
    for i, lay in enumerate(ir.layers):
        if lay.role == "EXISTING":
            out.append(0.0)
            continue
        abs_nm, rel = tool.get(i, (0.0, 0.0))
        out.append(max(lock.tol_abs_nm, lock.tol_rel * lay.thickness_nm, lay.tol_nm, abs_nm, rel * lay.thickness_nm))
    return out


def thickness_excess(ir: MetaIR, lock: InitLock, packs: DataPacks) -> float:
    """Relative amount by which the thickest stack inside the tolerance box exceeds the locked total thickness."""
    if lock.total_thickness_max_mm is None or not ir.layers:
        return 0.0
    worst_nm = sum(x.thickness_nm + h for x, h in zip(ir.layers, layer_tolerances(ir, lock, packs)))
    cap_nm = lock.total_thickness_max_mm * 1e6
    return 0.0 if worst_nm <= cap_nm * (1 + 1e-12) else worst_nm / cap_nm - 1


def _within_thickness(report: PhysicsReport, ir: MetaIR, lock: InitLock, packs: DataPacks) -> PhysicsReport:
    """Fail closed on a stack that can be thicker than the lock allows, whatever its spectrum does."""
    excess = thickness_excess(ir, lock, packs)
    if not excess:
        return report
    cap = lock.total_thickness_max_mm
    cert = _bound_violation(
        ir, "TOTAL_THICKNESS_CAP", cap, cap * (1 + excess), "mm",
        f"The stack can be {cap * (1 + excess):.6g} mm thick including tolerance; the lock allows at most {cap:g} mm.")
    return replace(report, status="REFUTED", certificate=cert)


def optical_stack(ir: MetaIR, lock: InitLock, packs: DataPacks, wavelength_nm: float) -> tmm.Stack:
    theta = math.radians(lock.incidence_deg)
    n0 = 1.0 if ir.incident_medium == "air" else packs.nk(ir.incident_medium, wavelength_nm).real
    inc = n0 * math.sin(theta)

    def medium(name: str) -> tuple[complex, complex]:
        n = packs.nk(material_id(name), wavelength_nm)
        cos = (1 - (inc / n) ** 2) ** 0.5
        if (n * cos).imag < 0:
            cos = -cos
        return n * cos, cos

    released = {
        s.target for s in ir.process if s.operator_id in packs.operators and packs.operators[s.operator_id].etchants
    }
    layers = []
    for i, (lay, h) in enumerate(zip(ir.layers, layer_tolerances(ir, lock, packs))):
        if lay.role == "SACRIFICIAL" and f"layer_{i}" in released:  # optically an air gap after release
            cos = (1 - (inc + 0j) ** 2) ** 0.5
            eta, n = cos, 1.0 + 0j
        else:
            eta, cos = medium(lay.material)
            n = packs.nk(material_id(lay.material), wavelength_nm)
        layers.append(tmm.Layer(eta=eta, k=2 * math.pi * n * cos, d=lay.thickness_nm, h=h))
    return tmm.Stack(eta0=n0 * math.cos(theta), eta_s=medium(ir.substrate)[0], layers=tuple(layers))


def _dispersive(ir: MetaIR, packs: DataPacks, lo: float, hi: float) -> bool:
    names = [x.material for x in ir.layers] + [material_id(ir.substrate)]
    return any(abs(packs.nk(material_id(m), lo) - packs.nk(material_id(m), hi)) > 1e-6 for m in names)


def _optical(ir: MetaIR, lock: InitLock, packs: DataPacks) -> PhysicsReport:
    if lock.band_lo is None:
        raise ConfigError("an optical lock needs a wavelength band")
    lo, hi = lock.band_lo, lock.band_hi if lock.band_hi is not None else lock.band_lo
    for lay in ir.layers:
        n = packs.nk(material_id(lay.material), (lo + hi) / 2)
        if (n * n).imag < -1e-12:
            cert = _bound_violation(ir, "PASSIVITY_IM_EPS", 0.0, (n * n).imag, "1",
                                    f"{lay.material} has Im(eps) < 0 in a passive stack.")
            return PhysicsReport("REFUTED", certificate=cert)
    flags = []
    edges = [lo, hi]
    if hi > lo and _dispersive(ir, packs, lo, hi):
        pieces = math.ceil((hi - lo) / 25.0)
        edges = [lo + (hi - lo) * i / pieces for i in range(pieces + 1)]
        flags.append("DISPERSION_PIECEWISE_CONSTANT_25NM")
    chunks = list(zip(edges, edges[1:])) if hi > lo else [(lo, lo)]
    results: list[PropertyResult] = []
    stacks: list[tuple[tmm.Stack, float]] = []
    certificate: RefutationCertificate | None = None
    sens_out: tuple[DirectionalSensitivity, ...] = ()
    statuses = []
    for target in lock.targets:
        if target.name not in PROP_CODE:
            raise ConfigError(f"optical stacks cannot certify '{target.name}'")
        code, at_least = PROP_CODE[target.name], target.comparator == ">="
        requests, meta = [], []
        for a, b in chunks:
            st = optical_stack(ir, lock, packs, (a + b) / 2)
            nsub = max(1, math.ceil((b - a) / SUB_BAND_NM))
            requests.append(native.cert_request(st, 1 / b, 1 / a, nsub, code, at_least, target.threshold))
            meta.append(st)
        certs = [native.parse_cert(line, len(ir.layers)) for line, st in zip(native.run(requests), meta)]
        sign = 1.0 if at_least else -1.0
        refuted = [(c, st) for c, st in zip(certs, meta) if c.status == "REFUTED"]
        if refuted:
            worst, st = min(refuted, key=lambda x: sign * x[0].ce_value)
            status = "REFUTED"
        else:
            worst, st = min(zip(certs, meta), key=lambda x: sign * (x[0].bound if x[0].status == "CERTIFIED" else x[0].nominal_worst))
            status = "CERTIFIED" if all(c.status == "CERTIFIED" for c in certs) else "INCONCLUSIVE"
        statuses.append(status)
        sample_nu = worst.ce_nu
        aff = native.parse_bounds(native.run([f"AFF {st.encode()} {sample_nu!r} 0.0"])[0])
        first = None
        if aff is not None and code != "A":
            first = aff[0] if code == "R" else aff[1]
        bound = None
        if status == "CERTIFIED":
            bound = min(c.bound for c in certs) if at_least else max(c.bound for c in certs)
        nominal = (min if at_least else max)(c.nominal_worst for c in certs)
        open_bound = None
        if status == "INCONCLUSIVE":
            samples = [(st_i, 1 / (a + (b - a) * i / (GAP_SAMPLES - 1)))
                       for (a, b), st_i in zip(chunks, meta) for i in range(GAP_SAMPLES)]
            open_bound = _open_bound(samples, code, at_least)
        results.append(PropertyResult(
            target.name, target.comparator, target.threshold, status, nominal, bound, first,
            max(c.depth_used for c in certs), 1 / sample_nu, open_bound))
        stacks.append((st, sample_nu))
        value = worst.ce_value if math.isfinite(worst.ce_value) else nominal
        sens_out = tuple(
            DirectionalSensitivity(
                parameter_symbol=f"d_layer_{i}_{ir.layers[i].material}", current_value=lay.thickness_nm,
                required_threshold=target.threshold, unit="nm",
                signed_deficit=sign * (value - target.threshold),
                local_gradient=(worst.sens[i] / st.layers[i].h)
                if st.layers[i].h and math.isfinite(worst.sens[i]) else 0.0)
            for i, lay in sorted(enumerate(ir.layers), key=lambda p: -(abs(worst.sens[p[0]]) if math.isfinite(worst.sens[p[0]]) else 0.0))[:3]
        )
        if status == "REFUTED" and certificate is None:
            offsets = {f"layer_{i}": round(o, 6) for i, o in enumerate(worst.ce_offsets) if o}
            what = "nominally" if not offsets else "inside the thickness tolerance box"
            brief = (f"{target.name} reaches {worst.ce_value:.4f} at {1 / worst.ce_nu:.1f} nm {what}; "
                     f"the lock requires {target.comparator} {target.threshold:g}.")
            certificate = ToleranceCollapseWitness(
                family_id=ir.family_id, causal_scope="SUBSPACE_EXCLUDED", minimal_conflict_ids=(target.name,),
                property_name=target.name, threshold=target.threshold, counterexample_value=worst.ce_value,
                at_wavelength=1 / worst.ce_nu, counterexample_offsets=offsets, causal_brief=brief,
                mep=tolerance_mep(ir, target, list(worst.ce_offsets), 1 / worst.ce_nu))
    status = "REFUTED" if "REFUTED" in statuses else "INCONCLUSIVE" if "INCONCLUSIVE" in statuses else "CERTIFIED"
    report = PhysicsReport(status, tuple(results), certificate, sens_out, tuple(flags), tuple(stacks))
    return _within_thickness(report, ir, lock, packs)


def acoustic_stack(ir: MetaIR, lock: InitLock, packs: DataPacks, freq_hz: float) -> tmm.Stack:
    layers = []
    for lay, h in zip(ir.layers, layer_tolerances(ir, lock, packs)):
        if lay.material == "AIR":
            eta, k = 1 / (hom.RHO_AIR * hom.C_AIR), 2 * math.pi * freq_hz / hom.C_AIR
        else:
            if lay.material not in packs.jca:
                raise ConfigError(f"no JCA record for '{lay.material}'")
            eta, k = hom.jca_layer_constants(packs.jca[lay.material], freq_hz)
        layers.append(tmm.Layer(eta=eta, k=k, d=lay.thickness_nm * 1e-9, h=h * 1e-9))
    return tmm.Stack(eta0=1 / (hom.RHO_AIR * hom.C_AIR), eta_s=0.0, layers=tuple(layers))


def _acoustic(ir: MetaIR, lock: InitLock, packs: DataPacks) -> PhysicsReport:
    if lock.band_lo is None:
        raise ConfigError("an acoustic lock needs a frequency band")
    lo, hi = lock.band_lo, lock.band_hi if lock.band_hi is not None else lock.band_lo
    if ir.cell_period_mm is not None:
        ratio = ir.cell_period_mm * 1e-3 * hi / hom.C_AIR
        if ratio > TAU_QS_RESONATOR:
            cert = RegimeValidityWitness(
                family_id=ir.family_id, causal_scope="SUBSPACE_EXCLUDED", minimal_conflict_ids=("cell_period",),
                ratio_name="a_over_lambda", ratio=ratio, limit=TAU_QS_RESONATOR,
                causal_brief=(f"Cell period {ir.cell_period_mm:g} mm is {ratio:.2f} wavelengths at {hi:g} Hz; the "
                              f"equivalent-fluid closure is valid only up to {TAU_QS_RESONATOR}."),
                mep={"kind": "regime", "architecture": architecture_digest(ir)})
            return PhysicsReport("REFUTED", certificate=cert, regime_flags=("SPATIAL_DISPERSION",))
    n = 1 if hi == lo else ACOUSTIC_POINTS
    freqs = [lo if n == 1 else lo + (hi - lo) * i / (n - 1) for i in range(n)]
    results, stacks, certificate, statuses = [], [], None, []
    sens: tuple[DirectionalSensitivity, ...] = ()
    for target in lock.targets:
        if target.name != "absorption":
            raise ConfigError(f"acoustic stacks cannot certify '{target.name}'")
        at_least = target.comparator == ">="
        sts = [acoustic_stack(ir, lock, packs, f) for f in freqs]
        lines = native.run([native.cert_request(s, 1.0, 1.0, 1, "A", at_least, target.threshold) for s in sts])
        certs = [native.parse_cert(line, len(ir.layers)) for line in lines]
        sign = 1.0 if at_least else -1.0
        idx = min(range(len(certs)), key=lambda i: sign * (certs[i].ce_value if certs[i].status == "REFUTED"
                                                           else certs[i].nominal_worst))
        worst = certs[idx]
        got = {c.status for c in certs}
        status = "REFUTED" if "REFUTED" in got else "INCONCLUSIVE" if "INCONCLUSIVE" in got else "CERTIFIED"
        statuses.append(status)
        bound = (min if at_least else max)(c.bound for c in certs) if status == "CERTIFIED" else None
        nominal = (min if at_least else max)(c.nominal_worst for c in certs)
        open_bound = None
        if status == "INCONCLUSIVE":
            open_bound = _open_bound([(st_i, 1.0) for st_i in sts], "A", at_least)
        results.append(PropertyResult(target.name, target.comparator, target.threshold, status, nominal, bound,
                                      depth_used=max(c.depth_used for c in certs), at=freqs[idx],
                                      enclosure_bound=open_bound))
        stacks.append((sts[idx], 1.0))
        sens = tuple(
            DirectionalSensitivity(
                parameter_symbol=f"thickness_layer_{i}_{lay.material}", current_value=lay.thickness_nm * 1e-6, unit="mm",
                required_threshold=target.threshold, signed_deficit=sign * (worst.ce_value - target.threshold),
                local_gradient=(worst.sens[i] / (sts[idx].layers[i].h * 1e3)) if sts[idx].layers[i].h else 0.0)
            for i, lay in enumerate(ir.layers[:3]))
        if status == "REFUTED" and certificate is None:
            certificate = ToleranceCollapseWitness(
                family_id=ir.family_id, causal_scope="SUBSPACE_EXCLUDED", minimal_conflict_ids=(target.name,),
                property_name=target.name, threshold=target.threshold, counterexample_value=worst.ce_value,
                at_wavelength=freqs[idx], counterexample_offsets={},
                causal_brief=f"absorption is {worst.ce_value:.3f} at {freqs[idx]:.0f} Hz; required {target.comparator} {target.threshold:g}.",
                mep=tolerance_mep(ir, target, list(worst.ce_offsets), freqs[idx]))
    status = "REFUTED" if "REFUTED" in statuses else "INCONCLUSIVE" if "INCONCLUSIVE" in statuses else "CERTIFIED"
    report = PhysicsReport(status, tuple(results), certificate, sens, ("FREQUENCY_GRID_SAMPLED",), tuple(stacks))
    return _within_thickness(report, ir, lock, packs)


def _solid(ir: MetaIR, lock: InitLock, packs: DataPacks) -> tuple[float, float, float]:
    """(E_GPa, nu, yield_MPa); values stated in the lock win over the data pack."""
    rec = packs.solids.get(ir.lattice.material) if ir.lattice else None
    e = lock.solid_e_gpa or (rec and rec["e_gpa"])
    nu = lock.solid_nu if lock.solid_nu is not None else (rec and rec["nu"])
    if not e or nu is None:
        raise ConfigError(f"no solid properties for '{ir.lattice.material if ir.lattice else '?'}'")
    return float(e), float(nu), float(rec["yield_mpa"]) if rec else 0.0


def isotropic_upper(e_s: float, nu_s: float, rho: float, planar: bool) -> float:
    """Hashin-Shtrikman upper bound on the effective modulus of an isotropic void-solid composite, in GPa."""
    if planar:
        return hom.planar_bounds(e_s, nu_s, rho)["E_hi"]
    k, g = hom.bulk_shear(e_s, nu_s)
    return hom.hashin_shtrikman(k, g, 0, 0, rho)["E_hi"]


def _mechanical(ir: MetaIR, lock: InitLock, packs: DataPacks) -> PhysicsReport:
    lat = ir.lattice
    if lat is None:
        raise ConfigError("a mechanical design needs a lattice")
    e_s, nu_s, yield_mpa = _solid(ir, lock, packs)
    if lock.relative_density_max is not None and lat.relative_density > lock.relative_density_max + 1e-12:
        cert = _bound_violation(ir, "DENSITY_CEILING", lock.relative_density_max, lat.relative_density, "1",
                                "Relative density exceeds the locked ceiling.")
        return PhysicsReport("REFUTED", certificate=cert)
    tol_rho = max(lat.density_tol_rel, lock.tol_rel)
    rho_lo = lat.relative_density * (1 - tol_rho)
    rho_hi = min(lat.relative_density * (1 + tol_rho), 0.999)
    nom = evaluate_lattice(lat.topology, lat.relative_density, lat.inclination_deg)
    low = evaluate_lattice(lat.topology, rho_lo, lat.inclination_deg)
    high = evaluate_lattice(lat.topology, rho_hi, lat.inclination_deg)
    if low.slenderness > MAX_SLENDERNESS:
        cert = RegimeValidityWitness(
            family_id=ir.family_id, causal_scope="SUBSPACE_EXCLUDED", minimal_conflict_ids=("slenderness",),
            ratio_name="strut_slenderness", ratio=low.slenderness, limit=MAX_SLENDERNESS,
            causal_brief="Struts are too stocky for slender-beam closures.",
            mep={"kind": "regime", "architecture": architecture_digest(ir)})
        return PhysicsReport("REFUTED", certificate=cert, regime_flags=("STOCKY_STRUTS",))
    results, statuses, certificate = [], [], None
    for target in lock.targets:
        if target.name not in ("e_star_rel", "e_star_gpa"):
            raise ConfigError(f"lattices cannot certify '{target.name}'")
        scale = e_s if target.name == "e_star_gpa" else 1.0
        if lock.isotropic:
            upper = isotropic_upper(e_s, nu_s, lat.relative_density, lock.planar) / e_s * scale
            bound_name = "HASHIN_SHTRIKMAN_UPPER"
        else:
            upper, bound_name = lat.relative_density * scale, "VOIGT_UPPER"
        worst = (low.e_rel if target.comparator == ">=" else high.e_rel) * scale
        ok = worst >= target.threshold if target.comparator == ">=" else worst <= target.threshold
        if target.comparator == ">=" and target.threshold > upper:
            ok = False
            certificate = certificate or _bound_violation(
                ir, bound_name, upper, target.threshold, "GPa" if scale != 1 else "1",
                f"Requested stiffness exceeds the {bound_name} bound {upper:.4g} at this relative density.")
        if lock.isotropic and not isotropy_eligible(lat.topology, lock.planar):
            ok = False
            certificate = certificate or _bound_violation(
                ir, "ISOTROPY_SYMMETRY", 0.0, 1.0, "1",
                f"{lat.topology} is a {SYMMETRY.get(lat.topology, 'DIRECTIONAL').lower()} lattice; the lock requires "
                "isotropic stiffness.")
        if lock.isotropic and nom.e_rel * scale > upper * (1 + 1e-12):
            ok = False  # a closure that breaks the isotropic bound certifies nothing
            certificate = certificate or _bound_violation(
                ir, "HASHIN_SHTRIKMAN_INVARIANT", upper, nom.e_rel * scale, "GPa" if scale != 1 else "1",
                f"The {lat.topology} closure predicts more than any isotropic solid of this density can reach.")
        statuses.append("CERTIFIED" if ok else "REFUTED")
        results.append(PropertyResult(target.name, target.comparator, target.threshold, statuses[-1],
                                      nom.e_rel * scale, worst if ok else None))
        if not ok and certificate is None:
            certificate = _bound_violation(
                ir, "TOPOLOGY_STIFFNESS_CLOSURE", worst, target.threshold, "GPa" if scale != 1 else "1",
                f"{lat.topology} at relative density {lat.relative_density:g} reaches only {worst:.4g}.")
    if nom.buckling_margin < MIN_BUCKLING_MARGIN and certificate is None:
        statuses.append("REFUTED")
        certificate = _bound_violation(ir, "EULER_BUCKLING_MARGIN", nom.buckling_margin, MIN_BUCKLING_MARGIN, "1",
                                       "Strut Euler buckling margin is below 1.5 at the design strain.")
    if yield_mpa and nom.yield_margin(yield_mpa, e_s) < 1.0 and certificate is None:
        statuses.append("REFUTED")
        certificate = _bound_violation(ir, "STRUT_YIELD_MARGIN", nom.yield_margin(yield_mpa, e_s), 1.0, "1",
                                       "Strut stress exceeds yield at the design strain.")
    d_rho = (evaluate_lattice(lat.topology, lat.relative_density * 1.001, lat.inclination_deg).e_rel - nom.e_rel) / (
        lat.relative_density * 0.001)
    first = lock.targets[0]
    scale = e_s if first.name == "e_star_gpa" else 1.0
    sens = (DirectionalSensitivity(
        parameter_symbol="relative_density", current_value=lat.relative_density, unit="1",
        required_threshold=first.threshold, signed_deficit=low.e_rel * scale - first.threshold,
        local_gradient=d_rho * scale),)
    details = {"buckling_margin": nom.buckling_margin, "poisson": nom.poisson, "slenderness": nom.slenderness,
               "yield_margin": nom.yield_margin(yield_mpa, e_s) if yield_mpa else None}
    status = "REFUTED" if "REFUTED" in statuses else "CERTIFIED"
    flags = ("QUASI_STATIC",)
    if lock.isotropic and SYMMETRY.get(lat.topology) == "CUBIC":
        flags += ("CUBIC_SYMMETRY_ACCEPTED_AS_ISOTROPIC",)
    return PhysicsReport(status, tuple(results), certificate, sens, flags, details=details)


def _thermal(ir: MetaIR, lock: InitLock, packs: DataPacks) -> PhysicsReport:
    lam = ir.laminate
    if lam is None:
        raise ConfigError("a thermal design needs a laminate")
    recs = [packs.solids.get(m) for m in lam.materials]
    if any(r is None for r in recs) or len(recs) != 2:
        raise ConfigError("thermal laminates need two materials with data-pack records")
    if lock.total_thickness_max_mm is not None:
        raise ConfigError("the laminate closure has no layer thicknesses, so it cannot enforce a thickness cap")
    ks = [r["k_wmk"] for r in recs]
    corners = []
    fraction_tol = max(lam.fraction_tol, lock.tol_rel)
    for d in (-fraction_tol, 0.0, fraction_tol):
        f0 = min(max(lam.fractions[0] + d, 0.0), 1.0)
        corners.append(hom.laminate_conductivity(ks, [f0, 1 - f0]))
    nominal = corners[1]
    certificate, results, statuses = None, [], []
    for target in lock.targets:
        if target.name not in ("k_par", "k_perp"):
            raise ConfigError(f"laminates cannot certify '{target.name}'")
        i = 0 if target.name == "k_par" else 1
        pick = min if target.comparator == ">=" else max
        worst = pick(c[i] for c in corners)
        ok = worst >= target.threshold if target.comparator == ">=" else worst <= target.threshold
        statuses.append("CERTIFIED" if ok else "REFUTED")
        results.append(PropertyResult(target.name, target.comparator, target.threshold, statuses[-1], nominal[i],
                                      worst if ok else None))
        if not ok and certificate is None:
            certificate = _bound_violation(ir, "WIENER_LAMINATE", worst, target.threshold, "W/mK",
                                           f"Laminate reaches {target.name}={worst:.4g} W/mK.")
    ratio = min(c[0] / c[1] for c in corners)
    if lock.anisotropy_ratio_min is not None and ratio < lock.anisotropy_ratio_min:
        statuses.append("REFUTED")
        certificate = certificate or _bound_violation(
            ir, "ANISOTROPY_RATIO", ratio, lock.anisotropy_ratio_min, "1", "Anisotropy ratio below the locked minimum.")
    delta_t = lock.delta_t_service_k if lock.delta_t_service_k is not None else lam.delta_t_service_k
    strain = abs(recs[0]["cte_ppm"] - recs[1]["cte_ppm"]) * 1e-6 * delta_t
    if strain > MAX_CTE_STRAIN:
        statuses.append("REFUTED")
        certificate = certificate or _bound_violation(
            ir, "CTE_MISMATCH_STRAIN", MAX_CTE_STRAIN, strain, "1",
            f"Thermal mismatch strain {strain:.4f} over {delta_t:g} K exceeds {MAX_CTE_STRAIN}.")
    status = "REFUTED" if "REFUTED" in statuses else "CERTIFIED"
    details = {"k_par": nominal[0], "k_perp": nominal[1], "anisotropy": nominal[0] / nominal[1], "cte_strain": strain,
               "anisotropy_worst": ratio}
    return PhysicsReport(status, tuple(results), certificate, (), (), details=details)


_DOMAINS = {"OPTICAL": _optical, "RF_THZ": _optical, "ACOUSTIC": _acoustic, "MECHANICAL": _mechanical,
            "THERMAL": _thermal}


def evaluate_physics(ir: MetaIR, lock: InitLock, packs: DataPacks) -> PhysicsReport:
    return _DOMAINS[ir.physics_domain](ir, lock, packs)


def target_of(lock: InitLock, name: str) -> PropertyTarget:
    return next(t for t in lock.targets if t.name == name)
