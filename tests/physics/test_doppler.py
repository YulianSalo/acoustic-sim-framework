"""Doppler ratio against the closed form (analytic check)."""
from __future__ import annotations

import numpy as np
import pytest

from tests import targets as t

C = t.SOUND_SPEED
SRC = np.array([0.0, 0.0, 50.0])
OBS = np.array([1000.0, 0.0, 50.0])      # n_hat = +x (source -> observer)
N_HAT = np.array([1.0, 0.0, 0.0])
ZERO = np.zeros(3)


def expected_ratio(v_src, v_obs):
    return (C - np.dot(v_obs, N_HAT)) / (C - np.dot(v_src, N_HAT))


@pytest.mark.parametrize("v", [50.0, 100.0])
@pytest.mark.parametrize("name,v_src,v_obs", [
    ("source_approach", lambda v: v * N_HAT, lambda v: ZERO),
    ("source_recede", lambda v: -v * N_HAT, lambda v: ZERO),
    ("observer_approach", lambda v: ZERO, lambda v: -v * N_HAT),
    ("observer_recede", lambda v: ZERO, lambda v: v * N_HAT),
    ("both_approach", lambda v: v * N_HAT, lambda v: -0.5 * v * N_HAT),
    ("transverse_source", lambda v: v * np.array([0.0, 1.0, 0.0]), lambda v: ZERO),
    ("transverse_both", lambda v: v * np.array([0.0, 0.0, 1.0]),
     lambda v: v * np.array([0.0, 1.0, 0.0])),
])
def test_closed_form(name, v_src, v_obs, v):
    vs, vo = v_src(v), v_obs(v)
    got = t.doppler_shift_ratio(vs, vo, SRC, OBS)
    np.testing.assert_allclose(got, expected_ratio(vs, vo), rtol=1e-12, atol=0.0)
    if name.startswith("transverse"):
        np.testing.assert_allclose(got, 1.0, rtol=1e-12, atol=0.0)
    if name == "source_approach":
        assert got > 1.0
    if name == "source_recede":
        assert got < 1.0


def test_none_velocity_gives_unity():
    v = np.array([50.0, 0.0, 0.0])
    assert t.doppler_shift_ratio(None, v, SRC, OBS) == 1.0
    assert t.doppler_shift_ratio(v, None, SRC, OBS) == 1.0
    assert t.doppler_shift_ratio(None, None, SRC, OBS) == 1.0


@pytest.mark.parametrize("v_radial", [C - 1.0, C, C + 50.0])
def test_supersonic_clamp(v_radial):
    # Documents the clamp at environment/propagation.py:313: denominator is max(c - v, 1.0).
    v_src = v_radial * N_HAT
    v_obs = -30.0 * N_HAT
    got = t.doppler_shift_ratio(v_src, v_obs, SRC, OBS)
    np.testing.assert_allclose(got, (C - np.dot(v_obs, N_HAT)) / 1.0,
                               rtol=1e-12, atol=0.0)


# ── Convective amplification: source motion only ──

from acoustic_tracking.environment.propagation import convective_amplification  # noqa: E402


@pytest.mark.parametrize("v", (-120.0, -40.0, 0.0, 40.0, 120.0))
def test_convective_amplification_closed_form(v):
    assert convective_amplification(v * N_HAT, SRC, OBS) == pytest.approx((C / (C - v)) ** 2, rel=1e-12)


def test_convective_amplification_ignores_cross_motion_and_none():
    assert convective_amplification(np.array([0.0, 40.0, 0.0]), SRC, OBS) == pytest.approx(1.0)
    assert convective_amplification(None, SRC, OBS) == 1.0
    assert convective_amplification(40.0 * N_HAT, SRC, SRC.copy()) == 1.0


def _flat():
    axis = np.arange(-5_000.0, 5_000.0 + 1.0, 200.0)
    return t.make_terrain(axis, axis, np.zeros((axis.size, axis.size)))


def test_observer_motion_shifts_frequency_not_amplitude():
    """Observer moving toward the source: lines shift up, the level stays the source-only value."""
    terrain, line = _flat(), [(400.0, 1.0)]
    rest, f_rest = t.terrain_intensity(terrain, SRC, OBS, source_vel=40.0 * N_HAT, obs_vel=ZERO,
                                       spectral_lines=line, return_lines=True)
    move, f_move = t.terrain_intensity(terrain, SRC, OBS, source_vel=40.0 * N_HAT,
                                       obs_vel=-100.0 * N_HAT, spectral_lines=line, return_lines=True)
    assert f_move[0][0] / f_rest[0][0] == pytest.approx((C + 100.0) / C, rel=1e-12)
    # without atmosphere only the multipath factor sees the frequency; it is 1 at 50 m height
    # on 1 km only approximately, so compare against the multipath-free ratio
    off = t.terrain_intensity(terrain, SRC, OBS, spectral_lines=line)
    assert rest / off == pytest.approx(
        (C / (C - 40.0)) ** 2 * t.multipath_pressure_factor(terrain, f_rest[0][0], SRC, OBS), rel=1e-9)
    assert move / off == pytest.approx(
        (C / (C - 40.0)) ** 2 * t.multipath_pressure_factor(terrain, f_move[0][0], SRC, OBS), rel=1e-9)


def test_receiver_without_velocity_is_at_rest():
    terrain, line = _flat(), [(400.0, 1.0)]
    _, f_none = t.terrain_intensity(terrain, SRC, OBS, source_vel=40.0 * N_HAT,
                                    spectral_lines=line, return_lines=True)
    assert f_none[0][0] == pytest.approx(400.0 * C / (C - 40.0), rel=1e-12)
