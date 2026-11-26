"""Ground-station tracker (acoustic_tracking/fusion/gs_tracking.py): start, accuracy, consistency, gating, reset."""
from __future__ import annotations

import numpy as np
import pytest

from acoustic_tracking.fusion.gs_tracking import GroundStationTracker, StationBearing

# X layout: 2.83 km square + centre (2 km corner-centre), as in the simulation
H = 1414.0
STATIONS = [(-H, -H), (H, -H), (H, H), (-H, H), (0.0, 0.0)]


def _bearings(p, sigma, rng=None, stations=STATIONS):
    out = []
    for sx, sy in stations:
        az = np.arctan2(p[1] - sy, p[0] - sx)
        if rng is not None:
            az += rng.normal(0.0, sigma)
        out.append(StationBearing((sx, sy), float(az), float(sigma)))
    return out


def test_no_start_before_two_usable_bearings():
    trk = GroundStationTracker()
    p = np.array([300.0, -200.0])
    assert trk.update(0.0, _bearings(p, 0.01)[:1]) == 0 and not trk.is_initialised
    clamped = [StationBearing(b.station_xy, b.azimuth, np.radians(45.0)) for b in _bearings(p, 0.01)]
    assert trk.update(1.0, clamped) == 0 and not trk.is_initialised     # 45° clamp = no information
    assert np.isnan(trk.state).all() and np.isnan(trk.position_at(1.0)[0]).all()


def test_start_is_the_bearing_intersection():
    trk = GroundStationTracker()
    p = np.array([500.0, 250.0])
    assert trk.update(0.0, _bearings(p, 0.01)) == 5
    assert np.allclose(trk.state[:2], p, atol=1e-6) and np.allclose(trk.state[2:], 0.0)


def test_constant_velocity_target_is_tracked():
    rng = np.random.default_rng(7)
    trk = GroundStationTracker(sigma_accel=2.0)                 # matched to a constant-velocity target
    p0, v = np.array([-1200.0, -600.0]), np.array([40.0, 25.0])
    sigma = np.radians(2.0)
    errs = []
    for k in range(60):
        t = float(k)
        p = p0 + v * t
        trk.update(t, _bearings(p, sigma, rng))
        errs.append(np.linalg.norm(trk.position_at(t)[0] - p))
    assert np.median(errs[20:]) < 40.0                          # vs ~50-100 m per bearing at 1.5-3 km
    assert np.allclose(trk.state[2:], v, atol=8.0)


def test_nees_is_consistent_on_average():
    """Mean 2-D position NEES over many runs near 2 (chi-square, 2 dof)."""
    sigma = np.radians(2.0)
    nees = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        trk = GroundStationTracker(sigma_accel=1.0)
        p0, v = np.array([-800.0, 300.0]), np.array([30.0, -10.0])
        for k in range(40):
            t = float(k)
            p = p0 + v * t
            trk.update(t, _bearings(p, sigma, rng))
            if k >= 10:
                pos, cov = trk.position_at(t)
                e = pos - p
                nees.append(float(e @ np.linalg.solve(cov, e)))
    assert 1.4 < np.mean(nees) < 2.8


def test_wrapped_innovation_near_pi():
    """A target due west of a station (azimuth ±π) must not give a 2π innovation."""
    trk = GroundStationTracker()
    stations = [(1000.0, 0.0), (0.0, 1000.0), (0.0, -1000.0)]
    p = np.array([-500.0, 1e-3])
    trk.update(0.0, _bearings(p, 0.01, stations=stations))
    obs = _bearings(p, 0.01, stations=stations)
    obs[0] = StationBearing(obs[0].station_xy, -np.pi + 1e-4, 0.01)   # same direction, other side of ±π
    assert trk.update(1.0, obs) == 3 and trk.n_rejected == 0


def test_outlier_is_gated():
    trk = GroundStationTracker()
    p = np.array([200.0, 100.0])
    for k in range(10):
        trk.update(float(k), _bearings(p, np.radians(1.0)))
    bad = _bearings(p, np.radians(1.0))
    bad[2] = StationBearing(bad[2].station_xy, bad[2].azimuth + np.radians(40.0), np.radians(1.0))
    assert trk.update(10.0, bad) == 4 and trk.n_rejected == 1
    assert np.linalg.norm(trk.state[:2] - p) < 20.0


def test_reset_after_lost_and_restart():
    trk = GroundStationTracker(lost_after_s=5.0)
    p = np.array([0.0, 900.0])
    trk.update(0.0, _bearings(p, 0.01))
    assert trk.is_initialised
    q = np.array([-900.0, -900.0])
    assert trk.update(20.0, _bearings(q, 0.01)) == 5          # > 5 s without update: restart at q
    assert np.allclose(trk.state[:2], q, atol=1e-6)


def test_position_at_does_not_change_state():
    trk = GroundStationTracker()
    trk.update(0.0, _bearings(np.array([100.0, 100.0]), 0.01))
    trk.update(1.0, _bearings(np.array([130.0, 100.0]), 0.01))
    x, P = trk.state, trk.covariance
    pos, cov = trk.position_at(5.0)
    assert np.array_equal(trk.state, x) and np.array_equal(trk.covariance, P)
    assert cov[0, 0] > P[0, 0]                                   # uncertainty grows with prediction


def test_deterministic():
    a, b = GroundStationTracker(), GroundStationTracker()
    rng1, rng2 = np.random.default_rng(3), np.random.default_rng(3)
    for k in range(15):
        p = np.array([10.0 * k, -5.0 * k])
        a.update(float(k), _bearings(p, 0.02, rng1))
        b.update(float(k), _bearings(p, 0.02, rng2))
    assert np.array_equal(a.state, b.state) and np.array_equal(a.covariance, b.covariance)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_bearings_are_ignored(bad):
    trk = GroundStationTracker()
    obs = _bearings(np.array([0.0, 500.0]), 0.01)
    obs[0] = StationBearing(obs[0].station_xy, bad, 0.01)
    assert trk.update(0.0, obs) == 4


def test_state_at_predicts_without_changing_the_state():
    # the onboard EKF starts from the GS track state and covariance
    from acoustic_tracking.fusion.gs_tracking import GroundStationTracker
    trk = GroundStationTracker()
    x, P = trk.state_at(0.0)
    assert np.all(np.isnan(x)) and np.all(np.isnan(P))
    p = np.array([300.0, -200.0])
    trk.update(0.0, _bearings(p, np.radians(0.5)))
    x0, P0 = trk.state.copy(), trk.covariance.copy()
    x1, P1 = trk.state_at(2.0)
    np.testing.assert_array_equal(trk.state, x0)                 # state unchanged
    np.testing.assert_allclose(x1[:2], x0[:2] + 2.0 * x0[2:])    # constant-velocity prediction
    assert np.all(np.diag(P1) >= np.diag(P0)) and np.allclose(P1, P1.T)
    pos, cov = trk.position_at(2.0)
    np.testing.assert_array_equal(pos, x1[:2])
    np.testing.assert_array_equal(cov, P1[:2, :2])
