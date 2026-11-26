"""Spectral platform noise (sensing/noise_spectrum.py) and per-line SNR; terrain_intensity(return_lines)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from acoustic_tracking.environment.propagation import lw_to_power
from acoustic_tracking.sensing.noise_spectrum import (F_HI, F_LO, NoiseSpectrumModel, _goody_raw,
                                                      bpm_dstar_tripped, line_snr_db, wing_te_peak_hz)
from tests import targets as t

GRID = np.logspace(np.log10(F_LO), np.log10(F_HI), 6001)


@pytest.mark.parametrize("v", [0.0, 20.0, 40.0, 80.0])
def test_psd_integrates_to_the_broadband_totals(v):
    m = NoiseSpectrumModel()
    tot, psd = m.totals(v, 5.0), m.psd(GRID, v, 5.0)
    for k, total in tot.items():
        if total > 0:
            assert np.trapezoid(psd[k], GRID) == pytest.approx(total, rel=2e-3), k
    assert np.allclose(psd["total"], psd["rotor"] + psd["wing"] + psd["flow"] + psd["ambient"]
                       + psd["mic"])


def test_no_aero_noise_when_stationary():
    psd = NoiseSpectrumModel().psd(GRID, 0.0, 5.0)
    assert not psd["wing"].any() and not psd["flow"].any()


def test_bpm_dstar_tripped_branches():
    c = 0.15
    assert bpm_dstar_tripped(c, 2.0e5) == pytest.approx(0.0601 * 2.0e5 ** -0.114 * c, rel=1e-12)
    lg = math.log10(8.0e5)
    assert bpm_dstar_tripped(c, 8.0e5) == pytest.approx(
        10 ** (3.411 - 1.5397 * lg + 0.1059 * lg * lg) * c, rel=1e-12)
    assert bpm_dstar_tripped(c, 2.0e5) == pytest.approx(2.24e-3, rel=0.01)   # 20 m/s, c 0.15 m
    # the two branches meet near Re_c = 3e5 (within 3 %)
    assert bpm_dstar_tripped(c, 3.0e5) == pytest.approx(bpm_dstar_tripped(c, 3.0001e5), rel=0.03)


@pytest.mark.parametrize("v, bpm_band_peak", [(20.0, 1000.0), (40.0, 1587.0), (80.0, 2520.0)])
def test_wing_peak_near_the_bpm_band_peak(v, bpm_band_peak):
    # BPM TBL-TE 1/3-octave peak bands (noise_calibration.py, chord 0.15 m, tripped, alpha 0)
    assert wing_te_peak_hz(v, 0.15) == pytest.approx(bpm_band_peak, rel=0.12)


def test_wing_peak_follows_bpm_and_rises_with_speed():
    v, c = 40.0, 0.15
    re_c = v * c / 1.5e-5
    expected = 0.02 * (v / 343.0) ** -0.6 * v / bpm_dstar_tripped(c, re_c)
    assert wing_te_peak_hz(v, c) == pytest.approx(expected, rel=1e-12)
    assert wing_te_peak_hz(20.0, c) < wing_te_peak_hz(40.0, c) < wing_te_peak_hz(80.0, c)
    psd = NoiseSpectrumModel().psd(GRID, v, 5.0)["wing"]
    f_max = GRID[np.argmax(psd * GRID)]                       # peak of the per-log-f spectrum
    assert f_max == pytest.approx(wing_te_peak_hz(v, c), rel=0.02)


def test_goody_shape_slopes():
    """Goody: ~f² far below the peak, steep fall far above it."""
    lo = _goody_raw(np.array([20.0, 40.0]), 60.0, 0.3)
    assert 10 * math.log10(lo[1] / lo[0]) == pytest.approx(6.0, abs=1.0)    # ~ +6 dB/octave
    hi = _goody_raw(np.array([5000.0, 10000.0]), 20.0, 0.3)
    assert hi[1] < hi[0] / 4                                                 # falls faster than 6 dB/oct


def test_ambient_is_pink():
    psd = NoiseSpectrumModel().psd(np.array([100.0, 200.0, 400.0]), 0.0, 5.0)["ambient"]
    band = psd * np.array([100.0, 200.0, 400.0])                            # power per octave ∝ f·PSD
    assert np.allclose(band, band[0])


def test_line_snr_definition():
    psd = lambda f: np.full_like(np.asarray(f, float), 1e-9)              # noqa: E731
    lines = [(380.0, 1e-8), (760.0, 4e-8)]
    out = line_snr_db(lines, psd, 5.0)
    s1, s2 = 1e-8 / (1e-9 * 5.0), 4e-8 / (1e-9 * 5.0)
    assert out["combined"] == pytest.approx(10 * math.log10(s1 + s2))
    assert out["best"] == pytest.approx(10 * math.log10(s2)) and out["best_hz"] == 760.0
    assert line_snr_db(lines, psd, 1.0)["combined"] == pytest.approx(out["combined"] + 10 * math.log10(5))
    empty = line_snr_db([], psd, 5.0)
    assert empty["combined"] == -math.inf and math.isnan(empty["best_hz"])


def test_per_line_snr_far_above_broadband_ratio():
    """A tone against broadband noise: per-line SNR >> broadband ratio."""
    m = NoiseSpectrumModel()
    i_sig = 1e-12 * 10 ** (40 / 10)                                         # 40 dB, one line at 380 Hz
    broadband = 10 * math.log10(i_sig / sum(m.totals(40.0, 5.0).values()))
    per_line = line_snr_db([(380.0, i_sig)], lambda f: m.psd(f, 40.0, 5.0)["total"], 5.0)["combined"]
    assert per_line - broadband > 20.0


def _flat():
    x = np.linspace(-3000.0, 3000.0, 13)
    return t.make_terrain(x, x.copy(), np.zeros((13, 13)))


def test_terrain_intensity_return_lines_sums_to_the_mean_and_keeps_draws():
    terr = _flat()
    src, obs = np.array([0.0, 0.0, 300.0]), np.array([900.0, 500.0, 200.0])
    lines = [(380.0, 0.5), (760.0, 0.3), (1140.0, 0.2)]
    kw = dict(spectral_lines=lines, source_power_w=lw_to_power(111.0),
              source_vel=np.array([40.0, 0.0, 0.0]), obs_vel=np.array([-30.0, 10.0, 0.0]))
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    a = t.terrain_intensity(terr, src, obs, rng=r1, **kw)
    b, per = t.terrain_intensity(terr, src, obs, rng=r2, return_lines=True, **kw)
    assert a == b and r1.random() == r2.random()                              # same value, same draws
    assert sum(i for _, i in per) == pytest.approx(b, rel=1e-12)
    assert len(per) == 3 and all(f != fe for (f, _), (fe, _) in zip(per, lines))   # Doppler-shifted


def test_lift_rotors_stopped_removes_only_the_rotor_term():
    on, off = NoiseSpectrumModel(), NoiseSpectrumModel(lift_rotors_stopped=True)
    t_on, t_off = on.totals(40.0, 5.0), off.totals(40.0, 5.0)
    assert t_on["rotor"] > 0.0 and t_off["rotor"] == 0.0
    assert {k: v for k, v in t_off.items() if k != "rotor"} == {k: v for k, v in t_on.items() if k != "rotor"}
    p_on, p_off = on.psd(GRID, 40.0, 5.0), off.psd(GRID, 40.0, 5.0)
    assert not p_off["rotor"].any()
    assert np.allclose(p_off["total"], p_on["total"] - p_on["rotor"])
    offs = np.array([[0, 0, 0.2], [0.2, 0.2, 0], [-0.2, 0.2, 0], [-0.2, -0.2, 0], [0.2, -0.2, 0]])
    q = off.covariance(520.0, 40.0, 5.0, offs, 5.0)
    assert np.trace(q).real / 5 == pytest.approx(off.psd(np.array([520.0]), 40.0, 5.0)["total"][0] * 5.0)


def test_wing_total_speed_exponent_is_bpm_40():
    from acoustic_tracking.sensing.mic_array import WING_SPEED_EXP, wing_aero_noise_spl
    assert WING_SPEED_EXP == 40.0
    assert wing_aero_noise_spl(20.0, 62.0, 20.0) == pytest.approx(62.0, abs=1e-12)
    assert wing_aero_noise_spl(80.0, 62.0, 20.0) == pytest.approx(62.0 + 40.0 * math.log10(4.0), abs=1e-12)
    assert wing_aero_noise_spl(0.5, 62.0, 20.0) == 0.0


def test_screened_ambient_reduces_only_the_wind_part():
    from acoustic_tracking.sensing.mic_array import ambient_noise_spl, screened_ambient_spl
    # calm: no wind part, the 35 dB background passes the windscreen
    assert screened_ambient_spl(0.5, 15.0) == pytest.approx(35.0, abs=1e-9)
    # 4.5 m/s: wind part 47.9 dB -> 32.9 dB behind 15 dB, plus 35 dB background -> 37.1 dB
    assert screened_ambient_spl(4.5, 15.0) == pytest.approx(37.1, abs=0.05)
    # never below the background, never above the unscreened total
    for v in (2.0, 5.0, 10.0, 20.0):
        s = screened_ambient_spl(v, 15.0)
        assert 35.0 <= s <= ambient_noise_spl(v)
    # strong wind: approaches total - windscreen
    assert screened_ambient_spl(20.0, 15.0) == pytest.approx(ambient_noise_spl(20.0) - 15.0, abs=0.6)
    assert screened_ambient_spl(5.0, 0.0) == pytest.approx(ambient_noise_spl(5.0), abs=1e-9)
