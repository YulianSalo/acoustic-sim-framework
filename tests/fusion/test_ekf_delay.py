"""Onboard bearing-only EKF with the sound travel time: retarded-time model."""
from __future__ import annotations

import numpy as np
import pytest

from acoustic_tracking.fusion.tracking import BearingOnlyEKF

C = 340.0
DT = 0.2
X0 = np.array([400.0, 150.0, 300.0, -35.0, 20.0, 2.0])
O = np.array([-50.0, 30.0, 180.0])


def emission_point(p0, v, t, o, c=C):
    """Straight-line source p(t) = p0 + v t: position at the emission time of the sound at (t, o)."""
    te = t
    for _ in range(200):
        te = t - float(np.linalg.norm(p0 + v * te - o)) / c
    return p0 + v * te


def az_el(d):
    return np.array([np.arctan2(d[1], d[0]), np.arcsin(d[2] / np.linalg.norm(d))])


def test_jacobian_matches_finite_differences() -> None:
    ekf = BearingOnlyEKF(sound_speed=C)
    _, H, _ = ekf._measurement_model(X0, O)
    num = np.zeros((2, 6))
    for i in range(6):
        e = np.zeros(6)
        e[i] = 1e-4
        zp = ekf._measurement_model(X0 + e, O)[0]
        zm = ekf._measurement_model(X0 - e, O)[0]
        num[:, i] = (zp - zm) / 2e-4
    np.testing.assert_allclose(H, num, rtol=1e-5, atol=1e-10)


def test_predicted_bearing_points_to_the_emission_position() -> None:
    ekf = BearingOnlyEKF(sound_speed=C)
    q_true = emission_point(X0[:3], X0[3:], 0.0, O)
    z, _, _ = ekf._measurement_model(X0, O)
    np.testing.assert_allclose(z, az_el(q_true - O), atol=1e-9)
    q, tau = ekf.retarded_position(X0, O)
    assert tau == pytest.approx(np.linalg.norm(q_true - O) / C, rel=1e-9)


def test_default_is_the_old_model() -> None:
    old = BearingOnlyEKF()
    z, H, R = old._measurement_model(X0, O)
    np.testing.assert_array_equal(z, BearingOnlyEKF._h(X0, O))
    np.testing.assert_array_equal(H, BearingOnlyEKF._jacobian(X0, O))
    assert not R.any()


def test_manoeuvre_variance_grows_with_tau() -> None:
    ekf = BearingOnlyEKF(sound_speed=C, retard_accel=5.7)
    _, _, r_near = ekf._measurement_model(X0, X0[:3] - np.array([100.0, 0.0, 30.0]))
    _, _, r_far = ekf._measurement_model(X0, O)
    assert np.trace(r_far) > np.trace(r_near) > 0.0             # (½aτ²)²·|G|² ∝ r²
    _, tau = ekf.retarded_position(X0, O)
    assert tau > 1.0
    assert not BearingOnlyEKF(sound_speed=C)._measurement_model(X0, O)[2].any()   # a = 0


def _run(sound_speed, seed, n=150, sigma=np.radians(1.0)):
    """Source 39 m/s straight; follower 90 m/s on a circle (observable); start near truth."""
    rng = np.random.default_rng(seed)
    p0, v = np.array([600.0, 0.0, 400.0]), np.array([-30.0, 25.0, 0.0])
    ekf = BearingOnlyEKF(sigma_accel=0.1, dt=DT, sound_speed=sound_speed)   # truth: no accel
    P0 = np.diag([30.0 ** 2] * 3 + [5.0 ** 2] * 3)
    x0 = np.concatenate([p0, v]) + rng.multivariate_normal(np.zeros(6), P0)
    ekf.initialise_state(x0, P0)
    nees, err = [], []
    for k in range(1, n):
        t = k * DT
        o = np.array([300.0 * np.cos(0.3 * t), 300.0 * np.sin(0.3 * t), 250.0])
        z = az_el(emission_point(p0, v, t, o) - o) + rng.normal(0.0, sigma, 2)
        ekf.predict()
        ekf.update(o, z[0], z[1], sigma_az=sigma, sigma_el=sigma)
        e = ekf._x[:3] - (p0 + v * t)
        nees.append(float(e @ np.linalg.solve(ekf._P[:3, :3], e)))
        err.append(float(np.linalg.norm(e)))
    return np.array(nees), np.array(err), ekf.n_rejected


def test_monte_carlo_consistent_with_the_delay_model() -> None:
    runs = [_run(C, s) for s in range(40)]
    anees = np.mean([r[0][-50:] for r in runs], axis=0)          # last 10 s, averaged over runs
    lo, hi = 3.0 * (1 - 2.0 / np.sqrt(40 * 3 / 2)), 3.0 * (1 + 2.0 / np.sqrt(40 * 3 / 2))
    assert np.mean((anees > lo) & (anees < hi)) >= 0.8, np.median(anees)
    assert max(r[1][-1] for r in runs) < 100.0                    # no divergence
    assert np.mean([r[2] for r in runs]) < 3.0                    # few gate rejections


def test_without_the_model_the_filter_lags_and_rejects() -> None:
    with_model = [_run(C, s) for s in range(20)]
    without = [_run(None, s) for s in range(20)]
    assert np.median([r[1][-1] for r in without]) > 2.0 * np.median([r[1][-1] for r in with_model])
    assert np.median([r[0][-50:].mean() for r in without]) > 10.0


# ── re-seed support ───────────────────────────────────────

def test_reset_drops_the_state_and_keeps_counters() -> None:
    ekf = BearingOnlyEKF(sound_speed=C)
    ekf.initialise_state(X0, np.eye(6) * 100.0)
    z = az_el(emission_point(X0[:3], X0[3:], 0.0, O) - O)
    ekf.update(O, z[0], z[1], sigma_az=0.01, sigma_el=0.01)
    assert (ekf.n_accepted, ekf.n_rejected) == (1, 0)
    ekf.reset()
    assert not ekf.is_initialised and ekf.n_resets == 1 and ekf.n_accepted == 1
    ekf.predict()                                         # no-op when uninitialised
    assert not ekf.is_initialised
