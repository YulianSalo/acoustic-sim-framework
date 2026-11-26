"""Pyramid 5-mic array (centre mic raised 0.2 m) and the airborne-array hardware parameters."""
from __future__ import annotations

import contextlib
import io
import math

import numpy as np
import pytest

from acoustic_tracking.sensing.detection import doa_crb
from acoustic_tracking.sensing.mic_array import (MIC_ARM, MIC_CENTRE_HEIGHT, MIC_OFFSETS,
                                                 array_offsets, spl_to_intensity)
from acoustic_tracking.sensing.noise_spectrum import F_HI, F_LO, NoiseSpectrumModel
from acoustic_tracking.sensing.simulated_sensor import estimate_doa_lines

PYR = array_offsets()
EYE = np.eye(5)
LINES_F = (347.0, 520.0, 694.0, 1041.0)
NO_CLAMP = dict(sigma_min_deg=1e-9, sigma_max_deg=180.0)


def _dir(az, el):
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def test_geometry():
    assert MIC_CENTRE_HEIGHT == 0.2
    assert np.array_equal(array_offsets(MIC_ARM, 0.0), MIC_OFFSETS)       # planar = MIC_OFFSETS
    assert PYR[0].tolist() == [0.0, 0.0, 0.2]
    assert np.allclose(np.linalg.norm(PYR[1:, :2], axis=1), MIC_ARM) and np.all(PYR[1:, 2] == 0.0)
    assert np.allclose(array_offsets(MIC_ARM, -0.2)[0], [0, 0, -0.2])     # mic below also allowed


@pytest.mark.parametrize("el_deg", [16.0, -16.0, 5.0, -5.0])
def test_pyramid_resolves_the_elevation_sign(el_deg):
    d = _dir(0.4, math.radians(el_deg))
    lines = [(f, 1e-6) for f in LINES_F]
    out = estimate_doa_lines(1000 * d, np.zeros(3), lines, lambda f: 1e-10 * EYE, 1,
                             np.random.default_rng(3), offsets=PYR)
    assert np.sign(out[2]) == np.sign(d[2])
    assert math.degrees(math.acos(np.clip(out @ d, -1, 1))) < 3.0


def test_pyramid_crb_same_azimuth_and_finite_elevation_at_horizon():
    s = [10.0] * 4
    az_p, el_p = doa_crb(s, LINES_F, [EYE] * 4, PYR, 0.5, 0.0, **NO_CLAMP)
    az_0, el_0 = doa_crb(s, LINES_F, [EYE] * 4, MIC_OFFSETS, 0.5, 0.0, **NO_CLAMP)
    assert az_p == pytest.approx(az_0, rel=1e-9)        # top mic adds no azimuth aperture
    assert el_0 == math.radians(180.0)                  # planar: no elevation information
    assert math.radians(1.0) < el_p < math.radians(10.0)


def test_mic_self_noise_component():
    m = NoiseSpectrumModel()
    tot = m.totals(40.0, 5.0)["mic"]
    assert tot == pytest.approx(spl_to_intensity(25.0) * (F_HI - F_LO) / 19_980.0)
    psd = m.psd(np.array([300.0, 3000.0]), 40.0, 5.0)
    assert psd["mic"][0] == psd["mic"][1] == pytest.approx(tot / (F_HI - F_LO))
    assert np.all(psd["mic"] < 1e-4 * psd["total"])     # > 40 dB below the platform noise (~59 dB)
    assert np.allclose(m.coherence(500.0, PYR)["mic"], EYE)


def test_run_scenario_uses_the_hardware_parameters():
    from acoustic_tracking.environment.terrain import load_terrain
    from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature
    from terrain_uav_poc.simulation import (SimConfig, run_scenario, scenario_half_size,
                                            setup_scenario)
    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=6.0,
                    engine_signature=PistonEngineSignature(source_lw_db=111.0))
    with contextlib.redirect_stdout(io.StringIO()):
        terrain = load_terrain(half_size_m=scenario_half_size(cfg))
        r = run_scenario(terrain, cfg, setup_scenario(terrain, cfg, rng_seed=2))
    n = len(r.times)
    assert n > 0 and len(r.array_spl_log) == len(r.mic_overload_log) == len(r.doa_sigma_el_log) == n
    assert not r.mic_overload_log.any() and np.all(r.array_spl_log < cfg.mic_aop_db)
    att = math.radians(cfg.attitude_error_deg)
    assert np.all(np.asarray(r.doa_sigma_log) >= att - 1e-12)          # attitude error in σ
    assert np.all(np.asarray(r.doa_sigma_log) <= math.radians(45.0) + 1e-12)


def test_run_scenario_lift_rotors_stopped():
    import dataclasses
    from acoustic_tracking.environment.terrain import load_terrain
    from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature
    from terrain_uav_poc.simulation import (SimConfig, run_scenario, scenario_half_size,
                                            setup_scenario)
    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=2.0,
                    engine_signature=PistonEngineSignature(source_lw_db=111.0))
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        terrain = load_terrain(half_size_m=scenario_half_size(cfg))
        for stopped in (False, True):
            c = dataclasses.replace(cfg, lift_rotors_stopped=stopped)
            out[stopped] = run_scenario(terrain, c, setup_scenario(terrain, c, rng_seed=2))
    on, off = out[False], out[True]
    assert np.all(np.asarray(off.self_noise_spl_log) == 0.0)
    assert np.all(np.asarray(on.self_noise_spl_log) > 0.0)
    # same first step (identical start state): rotor noise removed -> lower level, higher SNR
    assert off.array_spl_log[0] < on.array_spl_log[0]
    assert off.snr_log[0] > on.snr_log[0]
    assert off.snr_line_log[0] > on.snr_line_log[0]
