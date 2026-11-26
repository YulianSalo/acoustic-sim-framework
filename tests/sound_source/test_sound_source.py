"""Sound source: trajectory factories (speed, altitude, harmonics).

Literal pins of the factory outputs. Terrain: the deterministic synthetic grid of
``tests/synthetic.py``.
"""
from __future__ import annotations


import numpy as np
import pytest

from tests import targets as t
from tests import synthetic

TWO_PI = 2 * np.pi
REL = 1e-12                                  # literal pins
Sig = t.Sig


@pytest.fixture(scope="module")
def terrain():
    g = synthetic.make_grid()
    return t.make_terrain(g["x_m"], g["y_m"], g["elev"])


def _draws(rng, n, freq_range=(0.01, 0.05)):
    """The make_harmonics draw order: (amplitude, frequency, phase) per harmonic."""
    return [(rng.uniform(0.3, 0.8), rng.uniform(*freq_range), rng.uniform(0, TWO_PI))
            for _ in range(n)]


# ── trajectory factories ────────────────────────────────────────

def test_make_harmonics_draw_order():
    rng, ref = np.random.default_rng(7), np.random.default_rng(7)
    assert t.make_harmonics(rng) == _draws(ref, 3)
    assert rng.bit_generator.state == ref.bit_generator.state
    h5 = t.make_harmonics(rng, n=5, freq_range=(0.002, 0.008))
    assert h5 == _draws(ref, 5, (0.002, 0.008))
    assert rng.bit_generator.state == ref.bit_generator.state


def test_harmonic_value_normalised():
    h = [(0.5, 0.02, 0.1), (0.3, 0.04, 1.0), (0.7, 0.011, 4.0)]
    ts = np.arange(0.0, 400.0, 0.7)
    vals = [t.harmonic_value(h, x) for x in ts]
    assert all(-1.0 <= v <= 1.0 for v in vals)
    for x, v in zip(ts[:50], vals):
        assert v == sum(a * np.sin(2 * np.pi * f * x + p) for a, f, p in h) / sum(a for a, _, _ in h)
    assert t.harmonic_value([(2.0, 0.0, np.pi / 2)], 123.0) == 1.0


def test_source_speed_factory():
    rng, ref = np.random.default_rng(3), np.random.default_rng(3)
    speed = t.source_speed_factory(rng, 70.0)
    h = _draws(ref, 3)
    assert rng.bit_generator.state == ref.bit_generator.state
    for x in np.arange(0.0, 600.0, 1.4):
        v = speed(x)
        assert v == 70.0 * (1.0 + 0.20 * t.harmonic_value(h, x))
        assert 56.0 - 1e-9 <= v <= 84.0 + 1e-9


@pytest.mark.parametrize(("seed", "base", "pins", "n_limited"), [
    (5, 300.0, (300.0, 331.693977410609, 309.44097078064243, 275.84403889738087,
                324.14875455762615, 324.17801714444664), 19),
    (6, 60.0, (60.0, 59.70298551526301, 56.38657755957037, 60.31123294614685,
               62.70826030299929, 62.723558534553604), 6),
    (5, 2500.0, (2500.0, 2762.4118734178514, 2546.775288352059, 2448.9719166790496,
                 2606.826997046147, 2607.126997046148), 4796),
    (6, 40.0, (50.0,) * 6, 0),              # base below the 50 m floor: the output floor
], ids=["base300", "base60", "base2500", "base40"])
def test_source_altitude_factory(seed, base, pins, n_limited):
    rng, ref = np.random.default_rng(seed), np.random.default_rng(seed)
    agl = t.source_altitude_factory(rng, base)
    _draws(ref, 3, (0.002, 0.008))
    assert rng.bit_generator.state == ref.bit_generator.state
    got = [agl(x) for x in (0.0, 100.0, 250.05, 600.0, 3599.95, 5000.0)]
    assert got == pytest.approx(list(pins), rel=REL)
    assert all(type(v) is float for v in got)
    nodes = [agl(x) for x in np.arange(0.0, 600.0, 0.1)]
    assert min(nodes) >= 50.0
    steps = [abs(b - a) for a, b in zip(nodes, nodes[1:])]
    assert max(steps) <= 6.0 * 0.1 + 1e-9
    assert sum(s > 6.0 * 0.1 - 1e-9 for s in steps) == n_limited     # steps at the 6 m/s limit
    assert agl(-10.0) == agl(0.0) and agl(9000.0) == agl(3600.0)
