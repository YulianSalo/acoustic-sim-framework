"""GS tracker with the sound travel time: retarded-time bearing model."""
from __future__ import annotations

import numpy as np
import pytest

from acoustic_tracking.fusion.gs_tracking import GroundStationTracker, StationBearing

C = 340.0
H = 195.0                                                   # source height above the stations (m)
STATIONS = [np.array(s, float) for s in ((-1400.0, -1400.0), (1400.0, -1400.0), (1400.0, 1400.0),
                                          (-1400.0, 1400.0), (0.0, 0.0))]


def retarded_azimuth(p0, v, t, s, c=C, h=H):
    """True azimuth at t from station s to a straight-line source p(t) = p0 + v t at height h."""
    te = t
    for _ in range(100):
        q = p0 + v * te
        te = t - np.sqrt(np.sum((q - s) ** 2) + h * h) / c
    q = p0 + v * te
    return float(np.arctan2(q[1] - s[1], q[0] - s[0]))


def test_jacobian_matches_finite_differences():
    trk = GroundStationTracker(sound_speed=C, source_height_m=H)
    trk._x = np.array([300.0, -200.0, 35.0, -20.0])
    s = STATIONS[1]
    az0, Hm, _ = trk._bearing_model(s)
    num = np.zeros(4)
    for i in range(4):
        e = np.zeros(4)
        e[i] = 1e-3
        trk._x = np.array([300.0, -200.0, 35.0, -20.0]) + e
        a_p = trk._bearing_model(s)[0]
        trk._x = np.array([300.0, -200.0, 35.0, -20.0]) - e
        a_m = trk._bearing_model(s)[0]
        num[i] = (a_p - a_m) / 2e-3
    np.testing.assert_allclose(Hm, num, rtol=1e-5, atol=1e-10)


def test_predicted_azimuth_is_the_retarded_one():
    p0, v = np.array([300.0, -200.0]), np.array([35.0, -20.0])
    trk = GroundStationTracker(sound_speed=C, source_height_m=H)
    trk._x = np.concatenate([p0, v])
    for s in STATIONS:
        assert trk._bearing_model(s)[0] == pytest.approx(retarded_azimuth(p0, v, 0.0, s), abs=1e-9)


def _run(sound_speed, seed, sigma=np.radians(0.5), n=120, dt=1.0):
    rng = np.random.default_rng(seed)
    p0, v = np.array([-1500.0, -300.0]), np.array([40.0, 5.0])
    trk = GroundStationTracker(sound_speed=sound_speed, source_height_m=H)
    err, nees = [], []
    for k in range(n):
        t = k * dt
        obs = [StationBearing((float(s[0]), float(s[1])),
                              retarded_azimuth(p0, v, t, s) + rng.normal(0.0, sigma), sigma)
               for s in STATIONS]
        trk.update(t, obs)
        if k >= 30:
            pos, cov = trk.position_at(t)
            e = pos - (p0 + v * t)
            err.append(float(np.linalg.norm(e)))
            nees.append(float(e @ np.linalg.solve(cov, e)))
    return np.median(err), np.mean(nees), np.max(err)


def test_delay_model_removes_the_lag_and_is_consistent():
    """Measured (100 seeds): error median 23 m (9 m in a world without delay: the current
    position is extrapolated over τ ≈ 4-6 s), NEES 2.0, no divergence."""
    res = [_run(C, seed) for seed in range(20)]
    err = np.median([r[0] for r in res])
    nees = np.mean([r[1] for r in res])
    assert err < 35.0, err
    assert 1.4 < nees < 2.8, nees                        # 2 dof: expected 2
    assert max(r[2] for r in res) < 200.0                # no divergence (99 % gate: 3 / 100)


def test_without_the_delay_model_the_track_lags():
    err, nees, _ = _run(None, 0)
    assert err > 100.0, err                              # ≈ |v| · r / c ≈ 200 m
    assert nees > 20.0, nees


def test_manoeuvre_variance_is_half_a_tau_squared_through_the_azimuth_gradient():
    x = np.array([300.0, -200.0, 35.0, -20.0])
    plain = GroundStationTracker(sound_speed=C, source_height_m=H)
    manoeuvre = GroundStationTracker(sound_speed=C, source_height_m=H, retard_accel=5.7)
    plain._x = manoeuvre._x = x
    s = STATIONS[2]
    az0, h0, e0 = plain._bearing_model(s)
    az1, h1, e1 = manoeuvre._bearing_model(s)
    assert (az0, e0) == (az1, 0.0) and np.array_equal(h0, h1)
    tau = -h1[2] / h1[0]                                  # H = [g A^-1, -tau g A^-1]
    q = x[:2] - x[2:] * tau
    r2 = float(np.sum((q - s) ** 2))
    assert e1 == pytest.approx((0.5 * 5.7 * tau ** 2) ** 2 / r2, rel=1e-9)
