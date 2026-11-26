"""Bearing-only EKF (fusion/tracking.py): paths not covered elsewhere.

Uninitialised calls, measurement and Jacobian floors, observability window, properties,
``state_summary``, constructor constants. Values are distinct per item, z is non-zero and
constructor values are not the defaults unless a default is the subject.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from tests import targets as t

KW = {"sigma_accel": 2.6, "dt": 0.35, "convergence_threshold": 220.0, "min_bearing_change_deg": 3.5,
      "observability_window": 4}                                  # defaults: 3.0, 0.2, 150, 5, 10
C0 = np.array([120.5, -340.25, 410.0])                            # follower, non-zero z
INIT = {"r_prior": 900.0, "sigma_xy": 310.0, "sigma_z": 170.0, "sigma_v": 23.0}


def _started(az=0.4, el=0.1, **kw):
    ekf = t.make_ekf(**{**KW, **kw})
    t.ekf_initialise(ekf, C0, az, el, **INIT)
    return ekf


def _azimuths(az_list, **kw):
    """Filter started at azimuth 0, then one update per azimuth (same follower, el 0.1, sigma 0.02)."""
    ekf = _started(az=0.0, **kw)
    for az in az_list:
        t.ekf_update(ekf, C0, az, 0.1, 0.02, 0.02)
    return ekf


# ── BearingOnlyEKF ──────────────────────────────────────────────


def test_ekf_uninitialised_calls_are_no_ops():
    ekf = t.make_ekf(**KW)
    assert not ekf.is_initialised and ekf._x is None and ekf._P is None
    t.ekf_predict(ekf)
    t.ekf_update(ekf, C0, 0.4, 0.1, 0.02, 0.03)
    assert ekf._x is None and ekf._P is None and ekf._az_history == []
    assert not ekf.is_initialised
    for v in (ekf.position, ekf.velocity):
        assert v.shape == (3,) and np.array_equal(v, np.zeros(3))
    assert t.ekf_position_std(ekf) == math.inf
    assert not t.ekf_is_converged(ekf)
    assert ekf.state_summary() == "EKF: uninit"
    with pytest.raises(ValueError):
        t.ekf_state(ekf)
    # follow-up: the same filter starts and runs normally
    t.ekf_initialise(ekf, C0, 0.4, 0.1, **INIT)
    t.ekf_predict(ekf)
    t.ekf_update(ekf, C0 + np.array([7.0, -3.0, 2.0]), 0.41, 0.12, 0.02, 0.03)
    x, p = t.ekf_state(ekf)
    assert ekf.is_initialised and ekf._az_history == [0.41]
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(p))


def test_ekf_constructor_constants_and_initialise():
    ekf = t.make_ekf(**KW)
    assert (ekf.sigma_accel, ekf.dt, ekf.convergence_threshold, ekf.observability_window) == (2.6, 0.35, 220.0, 4)
    assert ekf.min_bearing_change_rad == np.radians(3.5)
    dt, q = 0.35, float(2.6 ** 2)
    f = np.eye(6)
    f[0, 3] = f[1, 4] = f[2, 5] = dt
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt3 * dt
    qpp, qpv, qvv = q * (dt4 / 4.0) * np.eye(3), q * (dt3 / 2.0) * np.eye(3), q * dt2 * np.eye(3)
    np.testing.assert_array_equal(ekf._F, f)
    np.testing.assert_array_equal(ekf._Q, np.block([[qpp, qpv], [qpv, qvv]]))
    az, el = -2.3, 0.27
    t.ekf_initialise(ekf, C0, az, el, **INIT)
    x, p = t.ekf_state(ekf)
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    np.testing.assert_array_equal(x, np.concatenate([C0 + 900.0 * d, np.zeros(3)]))
    np.testing.assert_array_equal(p, np.diag([310.0 ** 2, 310.0 ** 2, 170.0 ** 2, 23.0 ** 2, 23.0 ** 2, 23.0 ** 2]))
    assert ekf._az_history == []                                   # initialise is not an update
    # defaults (constructor and initialise)
    dflt = t.make_ekf()
    assert (dflt.sigma_accel, dflt.dt, dflt.convergence_threshold, dflt.observability_window) == (3.0, 0.2, 150.0, 10)
    assert dflt.min_bearing_change_rad == np.radians(5.0)
    sig = inspect.signature(t.Ekf.initialise).parameters
    assert [sig[n].default for n in ("r_prior", "sigma_xy", "sigma_z", "sigma_v")] == [500.0, 400.0, 200.0, 50.0]
    t.ekf_initialise(dflt, C0, az, el)
    x, p = t.ekf_state(dflt)
    np.testing.assert_array_equal(x[:3], C0 + 500.0 * d)
    np.testing.assert_array_equal(np.diag(p), [400.0 ** 2, 400.0 ** 2, 200.0 ** 2, 50.0 ** 2, 50.0 ** 2, 50.0 ** 2])


def test_ekf_update_noise_order_and_azimuth_wrap():
    """One update = the documented equations (Joseph form, R = diag(sigma^2 + 1e-6), wrapped
    azimuth innovation), bitwise; sigma_az != sigma_el and both small enough that sigma^2 + 1e-6
    differs from max(sigma^2, 1e-6); the measurement sits across the +-pi cut from the prediction."""
    ekf = _started(az=-3.1, el=0.2)
    t.ekf_predict(ekf)
    x, p = t.ekf_state(ekf)
    c = C0 + np.array([11.0, -6.0, 4.5])
    az, el, s_az, s_el = 3.12, 0.23, 1e-4, 3e-4
    h, z = t.ekf_jacobian(x, c), t.ekf_h(x, c)
    nu = np.array([az, el]) - z
    nu[0] = (nu[0] + np.pi) % (2 * np.pi) - np.pi
    assert abs(nu[0]) < 0.2 and abs(az - z[0]) > 6.0               # the wrap matters here
    r = np.diag([s_az ** 2 + 1e-6, s_el ** 2 + 1e-6])
    s = h @ p @ h.T + r
    k = p @ h.T @ np.linalg.inv(s)
    ikh = np.eye(6) - k @ h
    t.ekf_update(ekf, c, az, el, s_az, s_el)
    x2, p2 = t.ekf_state(ekf)
    np.testing.assert_array_equal(x2, x + k @ nu)
    np.testing.assert_array_equal(p2, ikh @ p @ ikh.T + k @ r @ k.T)
    assert ekf._az_history == [3.12]                                # the raw (unwrapped) azimuth


def test_ekf_measurement_function_and_jacobian_floors():
    zero = np.zeros(3)
    for off in (np.zeros(3), np.array([3.0, 4.0, 12.0]) * (5e-7 / 13.0)):   # r = 0 and r = 5e-7 m
        x = np.concatenate([C0 + off, zero])
        assert float(np.linalg.norm(x[:3] - C0)) < 1e-6
        np.testing.assert_array_equal(t.ekf_h(x, C0), np.zeros(2))
    x = np.concatenate([C0 + np.array([3.0, 4.0, 12.0]) * (2e-6 / 13.0), zero])    # r = 2e-6 m
    dd = x[:3] - C0
    np.testing.assert_array_equal(t.ekf_h(x, C0), [np.arctan2(dd[1], dd[0]),
                                                  np.arcsin(np.clip(dd[2] / np.linalg.norm(dd), -1.0, 1.0))])
    cj = np.array([0.0, 0.0, 50.0])
    above = t.ekf_jacobian(np.array([0.0, 0.0, 350.0, 1.0, 2.0, 3.0]), cj)     # r_h = 0: both floors
    want = np.zeros((2, 6))
    want[1, 2] = np.sqrt(1e-9) / (300.0 * 300.0 + 1e-12)        # no extra 1/cos(el)
    np.testing.assert_array_equal(above, want)
    near = t.ekf_jacobian(np.array([3e-6, -4e-6, 300.0, 0.0, 0.0, 0.0]), cj)   # r_h^2 = 2.5e-11 < 1e-9
    assert near[0, 0] == -(-4e-6) / 1e-9 and near[0, 1] == 3e-6 / 1e-9 and near[0, 2] == 0.0
    assert np.all(near[:, 3:] == 0.0)
    # r^2 < 1e-9 (all floors active): offsets 2^-17, -2^-16, 2^-16 m are exact, so delta is exact; every
    # entry against the documented floors max(r_h^2, 1e-9), max(r^2, 1e-9), + 1e-12 
    tiny = t.ekf_jacobian(np.array([2.0 ** -17, -(2.0 ** -16), 50.0 + 2.0 ** -16, 4.0, 5.0, 6.0]), cj)
    dx, dy, dz = 2.0 ** -17, -(2.0 ** -16), 2.0 ** -16
    r_h2 = dx * dx + dy * dy
    r2 = r_h2 + dz * dz
    assert r2 < 1e-9
    r_hf, r_f = np.sqrt(max(r_h2, 1e-9)), np.sqrt(max(r2, 1e-9))
    assert r_f > 0.0
    want = np.zeros((2, 6))
    want[0, :3] = [-dy / max(r_h2, 1e-9), dx / max(r_h2, 1e-9), 0.0]
    want[1, :3] = [-(dx * dz) / (r2 * r_hf + 1e-12), -(dy * dz) / (r2 * r_hf + 1e-12),     # no 1/cos(el)
                   r_hf / (r2 + 1e-12)]
    np.testing.assert_array_equal(tiny, want)


def test_ekf_observability_window():
    r = np.radians(3.5)
    assert not _azimuths([0.0, 0.0, r])._is_observable                     # 3 < window 4
    assert not _azimuths([0.0, 1.0, -1.0])._is_observable                   # large change, short
    assert _azimuths([0.0, 0.0, 0.0, r])._is_observable                  # total == threshold
    assert not _azimuths([0.0, 0.0, 0.0, float(np.nextafter(r, 0.0))])._is_observable
    ekf = _azimuths([0.011 * k for k in range(1, 8)])
    assert ekf._az_history == [0.011 * k for k in range(3, 8)]                   # window + 1 kept
    # wrapped change: 3.1 -> -3.1 is 0.083 rad (< 5 deg) after np.unwrap, 6.2 rad without
    assert not _azimuths([3.1, -3.1], observability_window=2, min_bearing_change_deg=5.0)._is_observable
    assert _azimuths([3.1, -3.0], observability_window=2, min_bearing_change_deg=5.0)._is_observable


def test_ekf_state_properties_and_convergence():
    ekf = _started(az=-1.2, el=0.31)
    t.ekf_predict(ekf)
    t.ekf_update(ekf, C0 + np.array([5.0, 9.0, -2.0]), -1.18, 0.3, 0.015, 0.025)
    x, p = t.ekf_state(ekf)
    pos, vel = ekf.position, ekf.velocity
    np.testing.assert_array_equal(pos, x[:3])
    np.testing.assert_array_equal(vel, x[3:])
    pos[:] = 1e9
    vel[:] = -1e9
    np.testing.assert_array_equal(t.ekf_state(ekf)[0], x)                       # copies, not views
    assert t.ekf_position_std(ekf) == float(np.sqrt(np.trace(p[:3, :3])))
    r = np.radians(3.5)
    obs = [0.0, 0.0, 0.0, r]
    assert t.ekf_is_converged(_azimuths(obs, convergence_threshold=1e9))
    assert not t.ekf_is_converged(_azimuths(obs, convergence_threshold=1.0))          # std too large
    assert not t.ekf_is_converged(_azimuths(obs[:3], convergence_threshold=1e9))      # not observable
    big = _azimuths(obs, convergence_threshold=1e9)
    std = t.ekf_position_std(big)
    assert not t.ekf_is_converged(_azimuths(obs, convergence_threshold=std))         # strict <


def test_ekf_state_summary():
    ekf = _started(az=2.9, el=-0.15)
    t.ekf_predict(ekf)
    x, _ = t.ekf_state(ekf)
    std = t.ekf_position_std(ekf)
    assert ekf.state_summary() == f"EKF: pos=({x[0]:.0f},{x[1]:.0f},{x[2]:.0f})m std={std:.0f}m conv..."
    conv = _azimuths([0.0, 0.0, 0.0, np.radians(3.5)], convergence_threshold=1e9)
    x, _ = t.ekf_state(conv)
    assert t.ekf_is_converged(conv)
    assert conv.state_summary() == (f"EKF: pos=({x[0]:.0f},{x[1]:.0f},{x[2]:.0f})m "
                                    f"std={t.ekf_position_std(conv):.0f}m CONV")
    assert x[0] < 0.0 or x[1] < 0.0                                 # a signed coordinate is formatted
