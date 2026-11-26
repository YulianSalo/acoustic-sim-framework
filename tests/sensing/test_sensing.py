"""Sensing kernels and ground-station DOA.

Pins the behaviour including the documented simplifications (``estimate_doa_gs`` always zero,
ground-station bearing = true bearing + noise, default ``sigma_e``, rng required).
Terrain: the synthetic grid of ``tests/synthetic.py``.
"""
from __future__ import annotations


import numpy as np
import pytest

from acoustic_tracking.sensing.detection import doa_sigma_crb
from acoustic_tracking.sensing.mic_array import GS_MIC_OFFSETS, screened_ambient_spl
from acoustic_tracking.sensing.noise_spectrum import line_snr_db, pink_psd
from tests import targets as t
from tests import synthetic

SRC = np.array([-1900.0, -1400.0, 974.0])    # source, ~670 m above the synthetic ground
ST = np.array([100.0, -200.0, 305.5])        # station, 5 m above ground, line of sight to SRC
LINES_SPEED = 38.0                           # reference-UAV speed for the spectral lines (m/s)


@pytest.fixture(scope="module")
def terrain():
    g = synthetic.make_grid()
    return t.make_terrain(g["x_m"], g["y_m"], g["elev"])


@pytest.fixture(scope="module")
def atmo():
    # Cn2 1e-12: turbulence draws change the level (a weak Cn2 would hide draw-order errors)
    return t.make_atmo(wind_speed_ref=4.0, temp_lapse_rate_K_per_m=-0.003, turbulence_Cn2=1e-12)


def _sig():
    return t.make_engine_signature("PistonEngineSignature")


def _state(rng):
    return rng.bit_generator.state


def _twin(seed):
    return np.random.default_rng(seed), np.random.default_rng(seed)


# ── kernels and ground-station DOA ─────────────────────────────


def test_find_peaks_null_window():
    az, el = t.AZ_GRID, t.EL_GRID
    P = np.zeros((len(el), len(az)))
    P[40, 100] = 5.0
    P[43, 100] = 4.8     # 3 rows away: inside the +-3 null window of the first peak
    P[40, 103] = 4.7     # 3 columns away: inside the window
    P[40, 104] = 4.5     # 4 columns away: outside, reported second
    P[10, 20] = 3.0
    before = P.copy()
    got = t.find_peaks(P, az, el, n_peaks=4)
    assert got == [(float(az[100]), float(el[40]), 5.0), (float(az[104]), float(el[40]), 4.5),
                   (float(az[20]), float(el[10]), 3.0)]
    assert all(type(v) is float for peak in got for v in peak)
    assert t.find_peaks(P, az, el) == got[:1]
    assert np.array_equal(P, before)
    assert t.find_peaks(np.zeros((len(el), len(az))), az, el, n_peaks=2) == []


@pytest.mark.parametrize("src", [np.array([2100.0, -200.0, 450.0]),
                                 np.array([-1400.0, 1300.0, 650.0]),
                                 np.array([-2900.0, -260.0, 200.0])],
                         ids=["east", "northwest", "west"])
def test_estimate_doa_gs_returns_zeros(src):
    # calculate_3d_intensity returns |p| (real), so every phase difference is 0
    got = t.estimate_doa_gs(src, ST)
    assert got.shape == (3,) and got.dtype == np.float64
    assert np.array_equal(got, np.zeros(3))


def test_station_doa_2d_true_bearing_plus_noise(terrain, atmo):
    sig = _sig()
    lines = t.spectral_lines(sig, LINES_SPEED)
    vel = np.array([35.0, -12.0, 1.5])
    a, b = _twin(21)
    az, db, snr = t.station_doa_2d(terrain, a, SRC, ST, atmo=atmo, source_vel=vel, wind_speed=6.5,
                                   source_strength=1.5, spectral_lines=lines, gs_windscreen_db=17.0)
    # draw order: level (turbulence draws, default sigma_e), SNR, then one azimuth draw
    inten, rx = t.terrain_intensity(terrain, SRC, ST, atmo=atmo, rng=b, source_vel=vel,
                                    source_strength=1.5, spectral_lines=lines, return_lines=True)
    ambient_i = t.spl_to_intensity(screened_ambient_spl(6.5, 17.0))   # windscreen on the wind part only
    snr_exp = t.compute_snr_db(inten, 0.0, ambient_i)
    per_line = line_snr_db(rx, lambda f: pink_psd(f, ambient_i), 5.0)
    sigma = doa_sigma_crb(per_line["snr_lin"], per_line["f"], GS_MIC_OFFSETS)
    d = SRC[:2] - ST[:2]
    az_exp = np.arctan2(d[1], d[0]) + b.normal(0, sigma)      # true bearing (fallback) + noise
    assert az == az_exp and snr == snr_exp
    assert db == 10 * np.log10(max(inten, 1e-30) / 1e-12)
    assert _state(a) == _state(b)
    # guards: the draws are real (several), the noise is not zero, sigma_e is the default
    c = np.random.default_rng(21)
    c.normal(0, 1.0)
    assert _state(a) != _state(c)
    assert az != np.arctan2(d[1], d[0])
    alt = t.terrain_intensity(terrain, SRC, ST, atmo=atmo, rng=np.random.default_rng(21),
                              source_vel=vel, source_strength=1.5, spectral_lines=lines,
                              sigma_e=100_000.0)
    assert 10 * np.log10(max(alt, 1e-30) / 1e-12) != db


def test_kernel_floors_and_defaults(terrain, atmo):
    # both sides of the +-3 null window and the row bound beyond it
    az, el = t.AZ_GRID, t.EL_GRID
    P = np.zeros((len(el), len(az)))
    P[40, 100] = 5.0
    P[37, 100] = 4.9     # 3 rows below: nulled
    P[40, 97] = 4.8      # 3 columns left: nulled
    P[44, 100] = 4.6     # 4 rows above: outside, reported
    P[36, 100] = 4.55    # 4 rows below: outside, reported
    assert t.find_peaks(P, az, el, n_peaks=5) == [
        (float(az[100]), float(el[40]), 5.0), (float(az[100]), float(el[44]), 4.6),
        (float(az[100]), float(el[36]), 4.55)]
    # the 1e-30 power floor of _find_peaks (inclusive)
    for pwr, n in ((1e-20, 1), (1e-30, 1), (np.nextafter(1e-30, 0.0), 0)):
        Q = np.zeros((len(el), len(az)))
        Q[5, 7] = pwr
        assert len(t.find_peaks(Q, az, el)) == n, pwr
    # station_doa_2d defaults (wind 5.0, windscreen 15.0), ambient floor 0 dB, level floor 1e-30
    lines = t.spectral_lines(_sig(), LINES_SPEED)
    vel = np.array([35.0, -12.0, 1.5])
    a, b = _twin(71)
    got = t.station_doa_2d(terrain, a, SRC, ST, atmo=atmo, source_vel=vel, source_strength=1.5,
                           spectral_lines=lines)
    exp = t.station_doa_2d(terrain, b, SRC, ST, atmo=atmo, source_vel=vel, wind_speed=5.0,
                           source_strength=1.5, spectral_lines=lines, gs_windscreen_db=15.0)
    assert got == exp and _state(a) == _state(b)
    a, b = _twin(72)
    az_, db, snr = t.station_doa_2d(terrain, a, SRC, ST, atmo=atmo, source_vel=vel, wind_speed=6.5,
                                    source_strength=1e-8, spectral_lines=lines,
                                    gs_windscreen_db=200.0)
    inten = t.terrain_intensity(terrain, SRC, ST, atmo=atmo, rng=b, source_vel=vel,
                                source_strength=1e-8, spectral_lines=lines)
    assert inten < 1e-20                                                  # intensity floor active
    assert db == 10 * np.log10(max(inten, 1e-30) / 1e-12)
    # a 200 dB windscreen removes the wind part only; the 35 dB background passes
    assert screened_ambient_spl(6.5, 200.0) == pytest.approx(35.0, abs=1e-9)
    assert snr == t.compute_snr_db(inten, 0.0, t.spl_to_intensity(screened_ambient_spl(6.5, 200.0)))
