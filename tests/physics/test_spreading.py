"""Spherical spreading and linear absorption (analytic check)."""
from __future__ import annotations

import numpy as np
import pytest

from tests import targets as t

RADII = (10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0)
FREQS = (100.0, 400.0, 1000.0)
SIX_DB = 20.0 * np.log10(2.0)


def flat_terrain():
    """Zero-elevation terrain, 101 x 101 grid at 200 m spacing (+-10 km)."""
    axis = np.arange(-10_000.0, 10_000.0 + 1.0, 200.0)
    return t.make_terrain(axis, axis, np.zeros((axis.size, axis.size)))


def free_field_drops_db(freq: float) -> list[float]:
    """10*log10(I(r)/I(2r)) for each radius, |I| from calculate_3d_intensity."""
    src = np.array([0.0, 0.0, 100.0])
    out = []
    for r in RADII:
        obs = np.array([[r, 0.0, 100.0], [2.0 * r, 0.0, 100.0]])
        vec, _ = t.calculate_3d_intensity(freq, src, obs)
        i1, i2 = np.linalg.norm(vec, axis=-1)
        out.append(10.0 * np.log10(i1 / i2))
    return out


def terrain_intensity_drops_db() -> list[float]:
    terrain = flat_terrain()
    src = np.array([0.0, 0.0, 100.0])
    out = []
    for r in RADII:
        i1 = t.terrain_intensity(terrain, src, np.array([r, 0.0, 100.0]),
                                 atmo=None, source_vel=None, spectral_lines=None)
        i2 = t.terrain_intensity(terrain, src, np.array([2.0 * r, 0.0, 100.0]),
                                 atmo=None, source_vel=None, spectral_lines=None)
        out.append(10.0 * np.log10(i1 / i2))
    return out


@pytest.mark.parametrize("freq", FREQS)
def test_free_field(freq):
    drops = np.array(free_field_drops_db(freq))
    err = np.abs(drops - SIX_DB)
    assert err.max() <= 1e-9, f"max |drop - 6.0206 dB| = {err.max():.3e} dB"


def test_terrain_intensity_flat():
    drops = np.array(terrain_intensity_drops_db())
    err = np.abs(drops - SIX_DB)
    assert err.max() <= 1e-9, f"max |drop - 6.0206 dB| = {err.max():.3e} dB"


def test_absorption_linear():
    atmo = t.make_atmo()
    a = np.array([0.0, 0.0, 100.0])
    for length in (200.0, 1000.0, 3000.0):
        one = t.path_absorption_db(1000.0, atmo, a, a + [length, 0.0, 0.0])
        two = t.path_absorption_db(1000.0, atmo, a, a + [2.0 * length, 0.0, 0.0])
        assert one > 0.0
        np.testing.assert_allclose(two, 2.0 * one, rtol=1e-9, atol=0.0)
