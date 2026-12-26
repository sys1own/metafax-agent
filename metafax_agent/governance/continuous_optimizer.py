"""Zero-token deterministic bounded continuous optimizer for multilayer optical stacks.

Explores non-periodic per-layer thicknesses (and dielectric pair count when unlocked) using fast point TMM
with tolerance-corner margin scoring, then ALWAYS verifies any candidate through the exact outward-rounded
affine TMM oracle (`evaluate_physics`). Never certifies anything on its own.
"""

from __future__ import annotations

import math

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance.design_space import (
    SchemaFriction,
    apply_proposal,
    tunable_layer_indices,
    tunable_parameters,
)
from metafax_agent.schemas.metair import InitLock, LayerSpec, MetaIR
from metafax_agent.schemas.search import LocalProbeProposal
from metafax_agent.sim import tmm_affine as tmm
from metafax_agent.sim.evaluate import evaluate_physics, layer_tolerances, optical_stack

_MIN_THICKNESS_NM = 10.0
_MAX_THICKNESS_NM = 900.0
_STEP_SCHEDULE_NM = (60.0, 30.0, 15.0, 7.0, 3.0, 1.5, 0.5)
_MAX_PASSES_PER_STEP = 3
_OPT_SAMPLES = 9


def _probe(deltas: dict[str, float]) -> LocalProbeProposal:
    return LocalProbeProposal(
        proposal_id="opt",
        target_kind="BRIDGE_EDGE",
        target_id="opt",
        edit_operation="TUNE_UNIT_CELL_PARAMS",
        parameter_deltas=deltas,
        expected_gap_axis_closed="TOLERANCE_MARGIN_GAP",
        falsifiable_prediction="continuous optimization",
    )


def _with_thicknesses(ir: MetaIR, thicknesses: list[float]) -> MetaIR:
    layers = [
        LayerSpec.model_validate({**lay.model_dump(), "thickness_nm": round(d, 2)})
        for lay, d in zip(ir.layers, thicknesses)
    ]
    return MetaIR.model_validate({**ir.model_dump(), "layers": [x.model_dump() for x in layers]})


def _worst_margin(
    ir: MetaIR, lock: InitLock, packs: DataPacks, lams: list[float], tols: list[float], thicknesses: list[float],
) -> float:
    """Worst-case margin across the wavelength band (nominal + +/- uniform tolerance corners); >= 0 means meets lock."""
    # Build stacks once per wavelength using the trial thicknesses.
    base_stacks = []
    for lam in lams:
        st = optical_stack(ir, lock, packs, lam)
        layers = tuple(
            tmm.Layer(eta=lay.eta, k=lay.k, d=d, h=h, sigma=lay.sigma)
            for lay, d, h in zip(st.layers, thicknesses, tols)
        )
        base_stacks.append((tmm.Stack(eta0=st.eta0, eta_s=st.eta_s, layers=layers), 1.0 / lam))

    worst = math.inf
    zero = [0.0] * len(thicknesses)
    plus = [h for h in tols]
    minus = [-h for h in tols]
    alt = [h if i % 2 == 0 else -h for i, h in enumerate(tols)]
    alt2 = [-h if i % 2 == 0 else h for i, h in enumerate(tols)]
    has_tol = any(h > 0 for h in tols)
    corners = (zero, plus, minus, alt, alt2) if has_tol else (zero,)

    for idx, (st, nu) in enumerate(base_stacks):
        # Evaluate corners at band edges and center, nominal everywhere (fast & tolerance-aware).
        offsets_list = corners if (idx in (0, len(base_stacks) // 2, len(base_stacks) - 1)) else (zero,)
        for off in offsets_list:
            r, t = tmm.oracle_rt(st, nu, off)
            for target in lock.targets:
                val = r if target.name == "reflectance" else t if target.name == "transmittance" else 1.0 - r - t
                m = (val - target.threshold) if target.comparator == ">=" else (target.threshold - val)
                if m < worst:
                    worst = m
    return worst


def _coord_descent(
    ir: MetaIR, lock: InitLock, packs: DataPacks, lams: list[float], tunable_idxs: list[int],
    start_thicknesses: list[float],
) -> tuple[list[float], float]:
    tols = layer_tolerances(ir, lock, packs)
    ds = list(start_thicknesses)
    best = _worst_margin(ir, lock, packs, lams, tols, ds)
    for step in _STEP_SCHEDULE_NM:
        for _ in range(_MAX_PASSES_PER_STEP):
            improved = False
            for i in tunable_idxs:
                cur = ds[i]
                for delta in (-step, step):
                    cand = cur + delta
                    if cand < _MIN_THICKNESS_NM or cand > _MAX_THICKNESS_NM:
                        continue
                    ds[i] = cand
                    score = _worst_margin(ir, lock, packs, lams, tols, ds)
                    if score > best + 1e-6:
                        best = score
                        cur = cand
                        improved = True
                    else:
                        ds[i] = cur
            if not improved:
                break
    return ds, best


def optimize_optical_stack(
    ir: MetaIR, lock: InitLock, packs: DataPacks,
) -> tuple[dict[str, float], MetaIR] | None:
    """Deterministic non-periodic optical thickness optimization, verified by exact affine TMM.

    Returns `(parameter_deltas, certified_ir)` when the exact outward-rounded affine oracle certifies the
    optimized stack; returns `None` otherwise.
    """
    if ir.physics_domain not in ("OPTICAL", "RF_THZ") or not ir.layers or lock.band_lo is None:
        return None
    if any(t.name not in ("reflectance", "transmittance", "absorption") for t in lock.targets):
        return None
    base_tunable = tunable_parameters(ir, lock)
    if not base_tunable:
        return None

    lo, hi = lock.band_lo, lock.band_hi if lock.band_hi is not None else lock.band_lo
    lams = [lo + (hi - lo) * i / (_OPT_SAMPLES - 1) for i in range(_OPT_SAMPLES)] if hi > lo else [lo]

    is_ar = any((t.name == "reflectance" and t.comparator == "<=") or (t.name == "transmittance" and t.comparator == ">=")
                for t in lock.targets)
    cur_pairs = int(base_tunable.get("n_pairs", 0))
    if cur_pairs and is_ar:
        pair_candidates = list(dict.fromkeys([cur_pairs, 2, 3]))
    elif cur_pairs:
        pair_candidates = [cur_pairs]
    else:
        pair_candidates = [0]

    for pairs in pair_candidates:
        if pairs and pairs != cur_pairs:
            try:
                seed_ir = apply_proposal(ir, _probe({"n_pairs": float(pairs - cur_pairs)}), lock, packs)
            except SchemaFriction:
                continue
        else:
            seed_ir = ir

        idxs = tunable_layer_indices(seed_ir, lock)
        if not idxs or len(idxs) > 8:
            continue

        # Two deterministic initializations: current thicknesses and an AR-friendly low/thin-high seed.
        init_cur = [lay.thickness_nm for lay in seed_ir.layers]
        starts = [init_cur]
        if is_ar:
            lam_c = (lo + hi) / 2.0
            init_ar = []
            for i, lay in enumerate(seed_ir.layers):
                if i not in idxs:
                    init_ar.append(lay.thickness_nm)
                elif lay.role == "CAP":
                    init_ar.append(round(lam_c / (4.0 * packs.nk(lay.material, lam_c).real) * 0.7, 1))
                else:
                    n_val = packs.nk(lay.material, lam_c).real
                    init_ar.append(40.0 if n_val > 1.9 else 120.0)
            starts.append(init_ar)

        for start in starts:
            opt_ds, margin = _coord_descent(seed_ir, lock, packs, lams, idxs, start)
            if margin < -0.005:
                continue
            deltas: dict[str, float] = {}
            if pairs and pairs != cur_pairs:
                deltas["n_pairs"] = float(pairs - cur_pairs)
            for i in idxs:
                delta = round(opt_ds[i] - seed_ir.layers[i].thickness_nm, 4)
                if abs(delta) > 1e-6:
                    deltas[f"d_layer_{i}_nm"] = delta
            if not deltas or len(deltas) > 10:
                continue
            try:
                candidate = apply_proposal(ir, _probe(deltas), lock, packs)
            except SchemaFriction:
                continue
            if evaluate_physics(candidate, lock, packs).status == "CERTIFIED":
                return deltas, candidate
    return None
