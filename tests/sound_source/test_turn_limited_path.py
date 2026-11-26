"""Turn-limited fixed-wing source path (sound_source/trajectory.build_turn_limited_path)."""
from __future__ import annotations

import numpy as np
import pytest

from acoustic_tracking.sound_source.trajectory import (G_ACC, build_turn_limited_path,
                                                       source_speed_factory)
from tests import targets as t

H = 1414.0
WP = np.array([[-H, -H, 0.0], [H, -H, 0.0], [0.0, 0.0, 0.0], [H, H, 0.0], [-H, H, 0.0]])


@pytest.fixture
def terrain():
    x = np.linspace(-2414.0, 2414.0, 41)
    return t.make_terrain(x, x.copy(), np.zeros((41, 41)))


def _kin(pos, t_end, dt=0.2):
    ts = np.arange(0.0, t_end, dt)
    p = np.array([pos(tt)[:2] for tt in ts])
    v = np.gradient(p, ts, axis=0)
    a = np.gradient(v, ts, axis=0)
    return ts, p, v, a


@pytest.mark.parametrize("bank", [20.0, 30.0, 45.0])
def test_lateral_acceleration_is_bounded(terrain, bank):
    pos, _ = build_turn_limited_path(terrain, WP, lambda s: 40.0, lambda s: 200.0,
                                     t_max=400.0, max_bank_deg=bank)
    ts, p, v, a = _kin(pos, 400.0)
    limit = G_ACC * np.tan(np.radians(bank))
    an = np.linalg.norm(a[2:-2], axis=1)
    assert an.max() <= 1.05 * limit                    # FD noise margin
    assert an.max() >= 0.8 * limit                     # it does turn at the limit
    assert np.allclose(np.linalg.norm(v[2:-2], axis=1), 40.0, rtol=1e-3)


def test_speed_follows_speed_func_and_never_stops(terrain):
    rng = np.random.default_rng(1)
    spd = source_speed_factory(rng, 40.5, 0.05)
    pos, t_end = build_turn_limited_path(terrain, WP, spd, lambda s: 150.0, t_max=600.0)
    assert t_end == pytest.approx(600.0, abs=0.05)
    ts, p, v, a = _kin(pos, 600.0)
    sp = np.linalg.norm(v[2:-2], axis=1)
    ref = np.array([spd(tt) for tt in ts[2:-2]])
    assert np.max(np.abs(sp - ref)) < 0.5
    assert sp.min() > 0.9 * 40.5 * 0.95                # still flying at the end (cycled waypoints)


def test_stays_in_area_and_visits_waypoints(terrain):
    pos, _ = build_turn_limited_path(terrain, WP, lambda s: 42.0, lambda s: 150.0, t_max=900.0)
    ts, p, _, _ = _kin(pos, 900.0)
    assert np.abs(p).max() <= 2414.0
    radius = 42.0 ** 2 / (G_ACC * np.tan(np.radians(30.0)))
    for w in WP[:, :2]:
        assert np.min(np.linalg.norm(p - w, axis=1)) < 1.5 * radius + 5.0


def test_starts_at_first_waypoint_and_height_is_agl(terrain):
    pos, _ = build_turn_limited_path(terrain, WP, lambda s: 40.0, lambda s: 321.0, t_max=60.0)
    p0 = pos(0.0)
    assert np.allclose(p0[:2], WP[0, :2]) and p0[2] == pytest.approx(321.0)


def test_waypoint_inside_turn_circle_does_not_trap(terrain):
    """Two waypoints 50 m apart (inside the 283 m turn circle): the path still moves on."""
    wp = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [-1500.0, 1500.0, 0.0]])
    pos, _ = build_turn_limited_path(terrain, wp, lambda s: 40.0, lambda s: 150.0, t_max=300.0)
    _, p, _, _ = _kin(pos, 300.0)
    assert np.min(np.linalg.norm(p - wp[2, :2], axis=1)) < 500.0


def test_deterministic_and_needs_two_waypoints(terrain):
    a, _ = build_turn_limited_path(terrain, WP, lambda s: 40.0, lambda s: 150.0, t_max=100.0)
    b, _ = build_turn_limited_path(terrain, WP, lambda s: 40.0, lambda s: 150.0, t_max=100.0)
    assert all(np.array_equal(a(x), b(x)) for x in (0.0, 13.3, 77.7))
    with pytest.raises(ValueError):
        build_turn_limited_path(terrain, WP[:1], lambda s: 40.0, lambda s: 150.0, t_max=10.0)
