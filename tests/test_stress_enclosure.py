"""Stress finding ST-08: deep mirrors certify quickly, and the lossless enclosure is sound and matches across builds."""

from __future__ import annotations

import math
import random
import time

import pytest

from metafax_agent.sim import runtime_bridge as native
from metafax_agent.sim import tmm_affine as tmm


def _bragg(pairs: int, tol: float, substrate: float = 1.45) -> tmm.Stack:
    layers = []
    for _ in range(pairs):
        for index in (2.3, 1.45):
            layers.append(tmm.Layer(eta=index, k=2 * math.pi * index, d=1550 / 4 / index, h=tol))
    return tmm.Stack(1.0, substrate, tuple(layers))


def _certify(stack, lo, hi, threshold):
    return native.certify(stack, 1 / hi, 1 / lo, max(1, math.ceil((hi - lo) / 4)), "R", True, threshold)


def test_st08_a_thirty_pair_mirror_certifies_fast():
    started = time.monotonic()
    result = _certify(_bragg(30, 4.0), 1450, 1650, 0.999)
    assert result.status == "CERTIFIED" and result.bound >= 0.999
    assert time.monotonic() - started < 2.0


def test_st08_no_adversarial_or_random_sample_falls_below_the_certified_bound():
    stack = _bragg(30, 4.0)
    result = _certify(stack, 1450, 1650, 0.999)
    rng = random.Random(8)
    for sample in range(1000):
        if sample < 4:  # every layer at one vertex, then the two alternating vertices
            signs = [(1, -1, 1, -1)[sample] if i % 2 == 0 else (1, -1, -1, 1)[sample] for i in range(60)]
            offsets = [s * 4.0 for s in signs]
        else:
            offsets = [rng.choice((-4.0, 4.0, rng.uniform(-4, 4))) for _ in range(60)]
        nu = 1 / (rng.choice((1450, 1650)) if sample % 3 == 0 else rng.uniform(1450, 1650))
        assert tmm.oracle_rt(stack, nu, offsets)[0] >= result.bound - 1e-12


def _random_stack(rng: random.Random) -> tmm.Stack:
    layers = []
    for _ in range(rng.randint(1, 12)):
        index = rng.uniform(1.3, 2.6)
        layers.append(tmm.Layer(eta=index, k=2 * math.pi * index, d=rng.uniform(90, 400), h=rng.choice((0, 2, 20, 80))))
    return tmm.Stack(rng.choice((1.0, 1.5, 2.4)), rng.choice((1.0, 1.45, 3.5, layers[-1].eta)), tuple(layers))


def test_st08_polar_enclosure_is_sound_and_identical_in_both_builds():
    rng = random.Random(21)
    requests, expected = [], []
    for trial in range(200):
        stack = _random_stack(rng)
        lo = 1 / rng.uniform(900, 2400)
        hi = lo * (1 + (0.0, 1e-3, 0.3)[trial % 3])
        low, high = tmm.polar_bounds(stack, lo, hi)
        requests.append(f"POL {stack.encode()} {lo!r} {hi!r}")
        expected.append((low, high))
        for _ in range(30):
            offsets = [rng.choice((-x.h, x.h, rng.uniform(-x.h, x.h))) for x in stack.layers]
            value = tmm.oracle_rt(stack, rng.uniform(lo, hi), offsets)[0]
            assert low - 1e-9 <= value <= high + 1e-9
    for line, (low, high) in zip(native.run(requests), expected):
        got = [float(v) for v in line.split()]
        assert max(abs(got[0] - low), abs(got[1] - high)) <= 1e-11


@pytest.mark.parametrize(("pairs", "threshold"), [(8, 0.97), (15, 0.99)])
def test_st08_python_and_native_certifiers_agree_where_the_lossless_proof_is_used(pairs, threshold):
    stack = _bragg(pairs, 3.0)
    ours = tmm.certify(stack, 1 / 1650, 1 / 1450, 50, "R", True, threshold)
    theirs = _certify(stack, 1450, 1650, threshold)
    assert ours.status == theirs.status
    assert ours.status != "CERTIFIED" or ours.bound == pytest.approx(theirs.bound, abs=1e-11)


def test_st08_lossy_or_rough_stacks_keep_the_taylor_model():
    lossy = tmm.Stack(1.0, 1.45, (tmm.Layer(eta=1 + 6j, k=2 * math.pi * (1 + 6j), d=40, h=1),))
    assert not tmm.polar_applicable(lossy)
    assert native.run([f"POL {lossy.encode()} {1 / 1550!r} {1 / 1550!r}"]) == ["LOSSY"]


def test_st08_a_layer_thinner_than_its_tolerance_keeps_the_tight_enclosure():
    """A 3 nm coating with a 5 nm tolerance must not switch a whole deep stack back to the loose model."""
    def layer(eta, d, h):
        return tmm.Layer(eta=eta, k=2 * math.pi * eta, d=d, h=h)

    st = tmm.Stack(1.0, 1.45, tuple(layer(2.3, 168.5, 4) if i % 2 == 0 else layer(1.45, 267.2, 4) for i in range(20))
                   + (layer(1.5, 3.0, 5.0),))
    assert tmm.polar_applicable(st)
    rng = random.Random(5)
    for nu_lo, nu_hi in ((1 / 1550, 1 / 1550), (1 / 1480, 1 / 1450)):
        low, high = tmm.polar_bounds(st, nu_lo, nu_hi)
        rust = [float(x) for x in native.run([f"POL {st.encode()} {nu_lo!r} {nu_hi!r}"])[0].split()]
        assert rust == pytest.approx([low, high], abs=1e-11)
        for _ in range(1000):
            off = [rng.choice((-1, 1)) * x.h if rng.random() < 0.5 else rng.uniform(-x.h, x.h) for x in st.layers]
            r, _t = tmm.oracle_rt(st, rng.uniform(nu_lo, nu_hi), off)
            assert low - 1e-12 <= r <= high + 1e-12
    assert tmm.certify(st, 1 / 1650, 1 / 1450, 4, "R", True, 0.99).status == "CERTIFIED"
