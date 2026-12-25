"""Gate N-AFFINE and the 32-point Rust/Python parity gate."""

from __future__ import annotations

import itertools
import json
import math
import random

import pytest
from conftest import ROOT

from metafax_agent.schemas.errors import ParityError
from metafax_agent.sim import parity_32pt
from metafax_agent.sim import runtime_bridge as native
from metafax_agent.sim import tmm_affine as tmm

H, L, DH, DL = 2.30, 1.45, 168.48, 267.24


def _layer(n: float, d: float, h: float) -> tmm.Layer:
    return tmm.Layer(eta=n, k=2 * math.pi * n, d=d, h=h)


def _stack(layers: list[tuple[float, float, float]]) -> tmm.Stack:
    return tmm.Stack(1.0, 1.45, tuple(_layer(*x) for x in layers))


THREE = _stack([(H, DH, 3), (L, DL, 3), (H, DH, 3)])
TEN = _stack([(H, DH, 3), (L, DL, 3)] * 5)
TWENTY = _stack([(H, DH, DH * 0.02), (L, DL, DL * 0.02)] * 10)
PRETEST = json.loads((ROOT / "docs" / "specs" / "PRETEST_VERDICT.json").read_text())


def _corner_values(st: tmm.Stack, nu: float, limit: int = 4096) -> list[float]:
    signs = itertools.product((-1, 1), repeat=len(st.layers))
    if 2 ** len(st.layers) > limit:
        rng = random.Random(5)
        signs = [[rng.choice((-1, 1)) for _ in st.layers] for _ in range(limit)]
    return [tmm.oracle_rt(st, nu, [s * lay.h for s, lay in zip(c, st.layers)])[0] for c in signs]


@pytest.mark.parametrize("st,lam", [(THREE, 1550), (TEN, 1450), (TEN, 1550), (TEN, 1650), (TWENTY, 1550)])
def test_affine_enclosures_are_sound_and_tighter_than_naive_intervals(st, lam) -> None:
    nu = 1 / lam
    corners = _corner_values(st, nu)
    naive = tmm.interval_characteristic_width(st, nu)
    for kind in (tmm.Affine, tmm.Taylor):
        lo, hi = tmm.enclose(kind, st, nu).r
        assert lo <= min(corners) and max(corners) <= hi, f"{kind.__name__} misses a tolerance corner"
        assert hi - lo < naive[1] - naive[0]
    affine = tmm.enclose(tmm.Affine, st, nu).r
    taylor = tmm.enclose(tmm.Taylor, st, nu).r
    assert taylor[1] - taylor[0] < affine[1] - affine[0]


@pytest.mark.parametrize("lam,nominal", [(1450, 0.963075), (1550, 0.973012), (1650, 0.965663)])
def test_task1_nominals_match_the_pretest(lam, nominal) -> None:
    assert tmm.oracle_rt(TEN, 1 / lam)[0] == pytest.approx(nominal, abs=1e-6)
    assert tmm.smatrix_rt(TEN, 1 / lam)[0] == pytest.approx(nominal, abs=1e-6)


def test_stop_band_edge_is_certified_by_bounded_bisection() -> None:
    nu = 1 / 1450
    first_order = tmm.enclose(tmm.Affine, TEN, nu).r
    assert first_order[0] < 0.95 < tmm.oracle_rt(TEN, nu)[0], "the single first-order box straddles the threshold"
    for result in (tmm.certify(TEN, nu, nu, 1, "R", True, 0.95, max_depth=2),
                   native.certify(TEN, nu, nu, 1, "R", True, 0.95, max_depth=2)):
        assert result.status == "CERTIFIED" and result.depth_used <= 2 and result.bound >= 0.95


def test_bisection_never_reports_a_false_collapse() -> None:
    """A threshold just under the true worst case is unprovable at depth 0 but must not be called a collapse."""
    nu = 1 / 1450
    worst = min(_corner_values(TEN, nu))
    result = native.certify(TEN, nu, nu, 1, "R", True, worst - 1e-7, max_depth=1)
    assert result.status in ("CERTIFIED", "INCONCLUSIVE")
    refuted = native.certify(TEN, nu, nu, 1, "R", True, worst + 1e-4)
    assert refuted.status == "REFUTED" and refuted.ce_value < worst + 1e-4


@pytest.mark.parametrize("top", [False, True])
def test_whole_band_certification_matches_in_both_implementations(top) -> None:
    cap = _layer(1.50, 500, 0)
    layers = (cap, *TEN.layers) if top else (*TEN.layers, cap)
    st = tmm.Stack(1.0, 1.45, layers)
    a = native.certify(st, 1 / 1650, 1 / 1450, 50, "R", True, 0.95)
    b = tmm.certify(st, 1 / 1650, 1 / 1450, 50, "R", True, 0.95)
    assert a.status == b.status == "CERTIFIED" and a.depth_used <= 2
    assert a.bound == pytest.approx(b.bound, abs=1e-11)
    dense = min(tmm.oracle_rt(st, 1 / (1450 + 0.25 * i))[0] for i in range(801))
    assert 0.95 <= a.bound <= dense


def test_roughness_damping_lowers_reflectance_and_keeps_passivity() -> None:
    rough = tmm.Stack(1.0, 1.45, tuple(tmm.Layer(x.eta, x.k, x.d, 0.0, 8.0) for x in TEN.layers))
    r, t = tmm.oracle_rt(rough, 1 / 1550)
    assert r < tmm.oracle_rt(TEN, 1 / 1550)[0] and r + t < 1
    assert tmm.smatrix_rt(rough, 1 / 1550)[0] == pytest.approx(r, abs=1e-12)


def test_32_point_parity_gate() -> None:
    report = parity_32pt.run_parity()
    assert report.points == 32 and report.max_delta <= 1e-11
    assert PRETEST["verdict"] == "GO"
    extended = parity_32pt.run_parity(((TEN, 1 / 1550),))
    assert extended.points == 33 and extended.digest != report.digest


def test_parity_mismatch_is_fatal(monkeypatch) -> None:
    monkeypatch.setattr(parity_32pt, "TOLERANCE", -1.0)
    with pytest.raises(ParityError) as info:
        parity_32pt.run_parity()
    assert info.value.exit_code == 6
