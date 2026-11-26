"""Refraction shadow zone by ray theory: wind + lapse effective gradient."""
from __future__ import annotations

import numpy as np
import pytest

from acoustic_tracking.environment import atmosphere as atm

EAST, NORTH, WEST = 0.0, np.pi / 2, np.pi          # math angles (atan2(dy, dx))


def profile(**kw) -> atm.AtmosphericProfile:
    """Flat ground at 0 m ASL; defaults: wind 5 m/s at 10 m from 270° (west), ISA lapse."""
    return atm.AtmosphericProfile(ground_elevation=0.0, **kw)


def pts(src, obs) -> tuple[np.ndarray, np.ndarray]:
    return np.array(src, dtype=float), np.array(obs, dtype=float)


# ── angle convention ───────────────────────────────────────

@pytest.mark.parametrize("wind_from, theta, expected", [
    (270.0, EAST, 1.0), (270.0, WEST, -1.0), (270.0, NORTH, 0.0),
    (0.0, -np.pi / 2, 1.0), (0.0, NORTH, -1.0), (90.0, WEST, 1.0),
])
def test_wind_cos_meteorological_from_direction(wind_from, theta, expected) -> None:
    assert profile(wind_dir_deg=wind_from).wind_cos(theta) == pytest.approx(expected, abs=1e-12)


def test_effective_sound_speed_downwind_gets_full_wind() -> None:
    a = profile(wind_dir_deg=270.0)
    c, w = a.sound_speed(10.0), a.wind_speed(10.0)
    assert a.effective_sound_speed(10.0, EAST) == pytest.approx(c + w, rel=1e-12)   # old code: c
    assert a.effective_sound_speed(10.0, WEST) == pytest.approx(c - w, rel=1e-12)


# ── effective gradient ───────────────────────────────────────────────────────

def test_effective_gradient_closed_form() -> None:
    a = profile(wind_speed_ref=5.0, wind_power_exp=0.14, temp_lapse_rate_K_per_m=0.0065)
    z = 120.0
    thermal = (np.sqrt(atm.GAMMA * atm.R_AIR * (atm.T0 - 0.0065 * z))
               - np.sqrt(atm.GAMMA * atm.R_AIR * atm.T0)) / z
    wind = 5.0 * (z / 10.0) ** 0.14 / z
    assert a.effective_gradient(z, WEST) == pytest.approx(thermal - wind, rel=1e-12)
    assert a.effective_gradient(z, EAST) == pytest.approx(thermal + wind, rel=1e-12)
    assert thermal == pytest.approx(-0.0065 * 343.0 / (2 * atm.T0), rel=0.02)     # dc/dT = c/2T


# ── shadow distance ──────────────────────────────────────────────────────────

def test_shadow_distance_closed_form_lapse_only() -> None:
    a = profile(wind_speed_ref=0.0, temp_lapse_rate_K_per_m=0.009)
    src, obs = pts([3_000.0, 0.0, 200.0], [0.0, 0.0, 5.0])
    c0 = a.sound_speed(0.0)
    legs = [np.sqrt(2.0 * c0 / -a.effective_gradient(h, WEST) * h) for h in (200.0, 5.0)]
    assert atm.shadow_distance(a, src, obs) == pytest.approx(sum(legs), rel=1e-12)
    assert 5_000.0 < sum(legs) < 7_000.0                                         # R ≈ 64 km


def test_shadow_distance_is_symmetric_in_the_endpoints_for_lapse_only() -> None:
    a = profile(wind_speed_ref=0.0)
    src, obs = pts([3_000.0, 0.0, 200.0], [0.0, 0.0, 5.0])
    assert atm.shadow_distance(a, src, obs) == pytest.approx(atm.shadow_distance(a, obs, src), rel=1e-12)


def test_upwind_shadow_is_much_shorter_than_crosswind() -> None:
    a = profile()                                              # 5 m/s from the west
    up = atm.shadow_distance(a, *pts([2_000.0, 0.0, 200.0], [0.0, 0.0, 5.0]))      # sound to the west
    cross = atm.shadow_distance(a, *pts([0.0, 2_000.0, 200.0], [0.0, 0.0, 5.0]))
    assert 1_500.0 < up < 2_300.0
    assert cross > 3.0 * up


@pytest.mark.parametrize("kw, src", [
    (dict(), [-2_000.0, 0.0, 200.0]),                                           # downwind
    (dict(wind_speed_ref=0.0, temp_lapse_rate_K_per_m=-0.004), [2_000.0, 0.0, 200.0]),  # inversion
])
def test_no_shadow_for_downward_refraction(kw, src) -> None:
    a = profile(**kw)
    s, o = pts(src, [0.0, 0.0, 5.0])
    assert atm.shadow_distance(a, s, o) == float("inf")
    assert atm.refraction_shadow_db(a, s, o) == 0.0


@pytest.mark.parametrize("wind_from", [0.0, 90.0, 180.0, 270.0])
def test_airborne_pair_no_shadow_within_airborne_range(wind_from) -> None:
    """Both ends >= 150 m AGL, 10 m/s wind: r_s > 1.1 km (the 130 dB airborne gate range)."""
    a = profile(wind_speed_ref=10.0, wind_dir_deg=wind_from, temp_lapse_rate_K_per_m=0.009)
    for ang in np.linspace(0.0, 2 * np.pi, 16, endpoint=False):
        src, obs = pts([1_100.0 * np.cos(ang), 1_100.0 * np.sin(ang), 150.0], [0.0, 0.0, 150.0])
        assert atm.refraction_shadow_db(a, src, obs) == 0.0


# ── loss beyond r_s ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("loss", [10.0, 15.0, 20.0])
def test_loss_steps_at_the_shadow_distance(loss) -> None:
    a = profile(shadow_loss_db=loss)
    obs = np.array([0.0, 0.0, 5.0])
    r_s = atm.shadow_distance(a, np.array([2_000.0, 0.0, 200.0]), obs)
    near, far = np.array([0.99 * r_s, 0.0, 200.0]), np.array([1.01 * r_s, 0.0, 200.0])
    assert atm.refraction_shadow_db(a, near, obs) == 0.0
    assert atm.refraction_shadow_db(a, far, obs) == loss


def test_default_shadow_loss_is_15_db() -> None:
    assert profile().shadow_loss_db == atm.SHADOW_LOSS_DB == 15.0


def test_total_attenuation_contains_the_shadow_loss() -> None:
    src, obs = pts([2_500.0, 0.0, 200.0], [0.0, 0.0, 5.0])
    with_loss = atm.total_atmospheric_attenuation_db(500.0, profile(), src, obs)
    without = atm.total_atmospheric_attenuation_db(500.0, profile(shadow_loss_db=0.0), src, obs)
    assert with_loss - without == pytest.approx(15.0, abs=1e-9)


def test_lapse_heuristic_gone_ducting_never_negative() -> None:
    for lapse in (0.001, 0.0065, 0.009):
        a = profile(temp_lapse_rate_K_per_m=lapse)
        assert atm.thermal_ducting_db(a, *pts([5_000.0, 0.0, 10.0], [0.0, 0.0, 5.0])) == 0.0
