"""Terrain terms are exclusive: LOS -> multipath, NLOS -> diffraction only."""
from __future__ import annotations

import numpy as np
import pytest

from acoustic_tracking.environment import propagation
from tests import targets as t

LINES = [(400.0, 0.5), (800.0, 0.5)]
ZERO = np.zeros(3)


def ridge_terrain(height: float) -> t.Terrain:
    """Flat ground at 0 m with a north-south ridge of the given height at |x| <= 100 m."""
    axis = np.arange(-5_000.0, 5_000.0 + 1.0, 50.0)
    elev = np.zeros((axis.size, axis.size))
    elev[:, np.abs(axis) <= 100.0] = height
    return t.make_terrain(axis, axis, elev)


@pytest.fixture(autouse=True)
def fixed_multipath(monkeypatch):
    """Multipath factor fixed at 2.0, so the test does not depend on which rays the tracer finds."""
    monkeypatch.setattr(propagation, "multipath_pressure_factor", lambda *a, **k: 2.0)


def ratio_with_multipath(terrain, src, obs) -> float:
    """terrain_intensity with the multipath path on (zero velocities: Doppler 1) / off."""
    on = t.terrain_intensity(terrain, src, obs, source_vel=ZERO, obs_vel=ZERO, spectral_lines=LINES)
    off = t.terrain_intensity(terrain, src, obs, spectral_lines=LINES)
    return on / off


def test_nlos_path_gets_no_multipath_factor() -> None:
    terrain = ridge_terrain(400.0)
    src, obs = np.array([-2_000.0, 0.0, 150.0]), np.array([2_000.0, 0.0, 5.0])
    assert not t.check_los(terrain, src, obs)[0]
    assert ratio_with_multipath(terrain, src, obs) == 1.0


def test_los_path_keeps_the_multipath_factor() -> None:
    terrain = ridge_terrain(0.0)
    src, obs = np.array([-2_000.0, 0.0, 150.0]), np.array([2_000.0, 0.0, 5.0])
    assert t.check_los(terrain, src, obs)[0]
    assert ratio_with_multipath(terrain, src, obs) == pytest.approx(2.0, rel=1e-12)
