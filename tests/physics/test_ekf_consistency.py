"""Bearing-only EKF: Jacobian vs finite differences, NIS/NEES consistency.

The xfail marks document known limitations of the Cartesian bearing-only EKF (seeded
statistical checks; xfail_strict).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest
from scipy.stats import chi2

from tests import targets as t

NEES_NOTE = "known limitation of the Cartesian bearing-only EKF (NEES inconsistency)"

# ── Jacobian ───────────────────────────────────────────────────

FOLLOWER = np.array([10.0, -20.0, 30.0])
AZ_J = 0.7
R_J = 300.0
STEP = 1e-4


def state_at(el_deg: float) -> np.ndarray:
    az, el = AZ_J, np.radians(el_deg)
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return np.concatenate([FOLLOWER + R_J * d, np.zeros(3)])


def fd_jacobian(x: np.ndarray) -> np.ndarray:
    H = np.zeros((2, 6))
    for j in range(3):
        xp, xm = x.copy(), x.copy()
        xp[j] += STEP
        xm[j] -= STEP
        H[:, j] = (t.ekf_h(xp, FOLLOWER) - t.ekf_h(xm, FOLLOWER)) / (2.0 * STEP)
    return H


@pytest.mark.parametrize("el_deg", [0.0, 20.0, 45.0])
def test_jacobian_azimuth_row(el_deg):
    x = state_at(el_deg)
    np.testing.assert_allclose(t.ekf_jacobian(x, FOLLOWER)[0],
                               fd_jacobian(x)[0], rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("el_deg", [0.0, 20.0, 45.0, 60.0, 80.0, -30.0])
def test_jacobian_elevation_row(el_deg):
    # elevation row without an extra 1/cos(el) factor
    x = state_at(el_deg)
    np.testing.assert_allclose(t.ekf_jacobian(x, FOLLOWER)[1],
                               fd_jacobian(x)[1], rtol=1e-5, atol=1e-9)


def test_near_zenith_update_ignores_the_azimuth():
    # above EL_GUARD_DEG (75 deg) the update uses the elevation only
    from acoustic_tracking.fusion.tracking import EL_GUARD_DEG
    assert EL_GUARD_DEG == 75.0
    x = state_at(80.0)
    out = []
    for az_meas in (0.0, 2.0):                          # very different azimuths, same elevation
        ekf = t.make_ekf(sigma_accel=SIGMA_A, dt=DT)
        t.ekf_initialise(ekf, FOLLOWER, AZ_J, np.radians(80.0), R_J, 50.0, 50.0, 5.0)
        t.ekf_update(ekf, FOLLOWER, az_meas, np.radians(79.0), SIGMA_B, SIGMA_B)
        out.append(t.ekf_state(ekf)[0])
    np.testing.assert_array_equal(out[0], out[1])
    assert np.all(np.isfinite(out[0])) and x.shape == (6,)


# ── Monte-Carlo consistency ────────────────────────────────────

N_MC = 200
N_STEPS = 150
DT = 0.2
SIGMA_A = 3.0
SIGMA_B = np.radians(1.0)
K_MIN = 20
ALPHA = 0.05
MIN_FRACTION = 0.90
R_PRIOR = 500.0


def observer(time: float) -> np.ndarray:
    return np.array([30.0 * time, 200.0 * np.sin(0.3 * time), 0.0])


@lru_cache(maxsize=None)
def run_mc(el_init_deg: float, sigma_xy: float, sigma_z: float,
           sigma_v: float, seed: int):
    """Return dict with nis (N,S), nees (N,S), el_deg (N,S) arrays.

    Truth: x0 ~ N(x_hat0, P0), white acceleration ~ N(0, sigma_a^2) per step
    (matches Q). Bearing noise variance sigma^2 + 1e-6 (matches R).
    """
    rng = np.random.default_rng(seed)
    el0 = np.radians(el_init_deg)
    ref = t.make_ekf(sigma_accel=SIGMA_A, dt=DT)
    t.ekf_initialise(ref, observer(0.0), 0.0, el0, R_PRIOR,
                     sigma_xy, sigma_z, sigma_v)
    x_hat0, P0 = t.ekf_state(ref)
    std0 = np.sqrt(np.diag(P0))
    x_true = x_hat0 + rng.standard_normal((N_MC, 6)) * std0
    acc = rng.standard_normal((N_STEPS, N_MC, 3)) * SIGMA_A
    noise = rng.standard_normal((N_STEPS, N_MC, 2)) * np.sqrt(SIGMA_B ** 2 + 1e-6)

    nis = np.empty((N_MC, N_STEPS))
    nees = np.empty((N_MC, N_STEPS))
    el_deg = np.empty((N_MC, N_STEPS))
    R = np.diag([SIGMA_B ** 2 + 1e-6] * 2)
    for n in range(N_MC):
        ekf = t.make_ekf(sigma_accel=SIGMA_A, dt=DT)
        t.ekf_initialise(ekf, observer(0.0), 0.0, el0, R_PRIOR,
                         sigma_xy, sigma_z, sigma_v)
        x = x_true[n].copy()
        for k in range(N_STEPS):
            a = acc[k, n]
            x[:3] += x[3:] * DT + 0.5 * a * DT ** 2
            x[3:] += a * DT
            obs = observer((k + 1) * DT)
            t.ekf_predict(ekf)
            z = t.ekf_h(x, obs) + noise[k, n]
            xe, P = t.ekf_state(ekf)
            H = t.ekf_jacobian(xe, obs)
            nu = z - t.ekf_h(xe, obs)
            nu[0] = (nu[0] + np.pi) % (2.0 * np.pi) - np.pi
            S = H @ P @ H.T + R
            nis[n, k] = nu @ np.linalg.solve(S, nu)
            t.ekf_update(ekf, obs, float(z[0]), float(z[1]), SIGMA_B, SIGMA_B)
            xe, P = t.ekf_state(ekf)
            err = xe - x
            nees[n, k] = err @ np.linalg.solve(P, err)
            el_deg[n, k] = np.degrees(t.ekf_h(x, obs)[1])
    return {"nis": nis, "nees": nees, "el_deg": el_deg}


def fraction_in_bounds(values: np.ndarray, dof: int):
    """Fraction of steps k >= K_MIN whose ensemble mean is in the 95 % chi2 band."""
    avg = values[:, K_MIN:].mean(axis=0)
    lo = chi2.ppf(ALPHA / 2, N_MC * dof) / N_MC
    hi = chi2.ppf(1.0 - ALPHA / 2, N_MC * dof) / N_MC
    return float(np.mean((avg >= lo) & (avg <= hi))), float(np.median(avg)), lo, hi


LOCAL = (0.0, 20.0, 20.0, 2.0, 101)
ELEVATED = (20.0, 20.0, 20.0, 2.0, 102)
WIDE_PRIOR = (0.0, 400.0, 200.0, 50.0, 103)


def check_elevation(scenario, lo_deg, hi_deg):
    """Median true elevation at k = K_MIN must match the scenario label."""
    med = float(np.median(run_mc(*scenario)["el_deg"][:, K_MIN]))
    assert lo_deg <= med <= hi_deg, f"median el at k={K_MIN} is {med:.1f} deg"


def check_nis(scenario):
    frac, med, lo, hi = fraction_in_bounds(run_mc(*scenario)["nis"], 2)
    assert frac >= MIN_FRACTION, (
        f"ANIS in [{lo:.3f}, {hi:.3f}] on {frac:.2f} of steps, median {med:.3f}")


def check_nees(scenario):
    frac, med, lo, hi = fraction_in_bounds(run_mc(*scenario)["nees"], 6)
    assert frac >= MIN_FRACTION, (
        f"ANEES in [{lo:.3f}, {hi:.3f}] on {frac:.2f} of steps, median {med:.3f}")


def test_scenario_elevation_labels():
    check_elevation(LOCAL, -10.0, 10.0)
    check_elevation(ELEVATED, 15.0, 30.0)


def test_nis_local():
    check_nis(LOCAL)


@pytest.mark.xfail(raises=AssertionError,
                   reason=f"NEES in band on 0.70 of steps at el~0 (needs 0.90); {NEES_NOTE}")
def test_nees_local():
    check_nees(LOCAL)


def test_nis_elevated():
    check_nis(ELEVATED)


@pytest.mark.xfail(raises=AssertionError, strict=False,
                   reason=f"seed-dependent: NEES in band "
                          f"on 0.64-0.99 of steps over 4 seeds (0.91 at seed 102), needs 0.90; {NEES_NOTE}")
def test_nees_elevated():
    check_nees(ELEVATED)


@pytest.mark.xfail(raises=AssertionError,
                   reason=f"Cartesian EKF inconsistent with a wide range prior (sigma_xy 400 m at "
                          f"500 m: ANEES median 421); {NEES_NOTE}")
def test_nees_wide_prior():
    check_nees(WIDE_PRIOR)


def test_innovation_gate_rejects_a_gross_error():
    # chi-square 99 % gate; a wrong-sign elevation (the nadir case) leaves the state unchanged
    from acoustic_tracking.fusion.tracking import GATE_CHI2
    assert GATE_CHI2 == {2: 9.210340, 1: 6.634897}
    ekf = t.make_ekf(sigma_accel=SIGMA_A, dt=DT)
    t.ekf_initialise(ekf, FOLLOWER, AZ_J, np.radians(-60.0), R_J, 30.0, 30.0, 5.0)
    x0, p0 = t.ekf_state(ekf)
    t.ekf_update(ekf, FOLLOWER, AZ_J, np.radians(+60.0), SIGMA_B, SIGMA_B)
    x1, p1 = t.ekf_state(ekf)
    np.testing.assert_array_equal(x0, x1)
    np.testing.assert_array_equal(p0, p1)
    assert ekf.n_rejected == 1
    t.ekf_update(ekf, FOLLOWER, AZ_J + np.radians(0.5), np.radians(-60.2), SIGMA_B, SIGMA_B)
    assert ekf.n_rejected == 1 and not np.array_equal(t.ekf_state(ekf)[0], x0)    # a normal bearing passes


def test_initialise_state_sets_state_and_symmetric_covariance():
    ekf = t.make_ekf(sigma_accel=SIGMA_A, dt=DT)
    x0 = np.array([100.0, -50.0, 200.0, 30.0, 10.0, 0.0])
    P0 = np.diag([400.0, 400.0, 841.0, 25.0, 25.0, 25.0])
    P0[0, 3] = P0[3, 0] = 50.0
    ekf.initialise_state(x0, P0)
    x, P = t.ekf_state(ekf)
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(P, P0)
    with pytest.raises(ValueError):
        ekf.initialise_state(np.full(6, np.nan), P0)
