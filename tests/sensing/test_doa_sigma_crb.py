"""Bearing std from the per-line SNR (sensing/detection.doa_sigma_crb) and its use in station_doa_2d."""
from __future__ import annotations

import math

import numpy as np
import pytest

from acoustic_tracking.environment.propagation import lw_to_power
from acoustic_tracking.sensing.detection import doa_sigma_crb
from acoustic_tracking.sensing.mic_array import (GS_MIC_ARM, GS_MIC_OFFSETS, MIC_ARM, MIC_OFFSETS, SOUND_SPEED,
                                                 screened_ambient_spl)
from acoustic_tracking.sensing.noise_spectrum import line_snr_db, pink_psd
from tests import targets as t

NO_CLAMP = dict(sigma_min_deg=1e-9, sigma_max_deg=180.0)


def _k(f):
    return 2 * math.pi * f / SOUND_SPEED


def test_x_array_closed_form():
    """X-array (centre + 4 at arm d): J = 4·N·s·k²·d², σ = 1/(2·k·d·sqrt(N·s))."""
    s, f, n = 50.0, 400.0, 3.0
    got = doa_sigma_crb([s], [f], MIC_OFFSETS, n_snap=n, **NO_CLAMP)
    assert got == pytest.approx(1.0 / (2 * _k(f) * MIC_ARM * math.sqrt(n * s)), rel=1e-12)


def test_triangle_closed_form():
    """3-mic triangle at radius R: J = 3·N·s·k²·R²."""
    s, f = 20.0, 700.0
    got = doa_sigma_crb([s], [f], GS_MIC_OFFSETS, **NO_CLAMP)
    assert got == pytest.approx(1.0 / math.sqrt(3 * s * _k(f) ** 2 * GS_MIC_ARM ** 2), rel=1e-12)


def test_fisher_adds_over_lines_and_gain_counts_once():
    one = doa_sigma_crb([10.0], [500.0], MIC_OFFSETS, **NO_CLAMP)
    two = doa_sigma_crb([10.0, 10.0], [500.0, 500.0], MIC_OFFSETS, **NO_CLAMP)
    assert two == pytest.approx(one / math.sqrt(2), rel=1e-12)
    # halving the bin doubles the per-line SNR: σ / sqrt(2) — the gain enters once, no extra term
    lines, psd = [(500.0, 1e-9)], (lambda f: np.full_like(np.asarray(f, float), 1e-12))
    a = line_snr_db(lines, psd, 5.0)
    b = line_snr_db(lines, psd, 2.5)
    sa = doa_sigma_crb(a["snr_lin"], a["f"], MIC_OFFSETS, **NO_CLAMP)
    sb = doa_sigma_crb(b["snr_lin"], b["f"], MIC_OFFSETS, **NO_CLAMP)
    assert sb == pytest.approx(sa / math.sqrt(2), rel=1e-12)


def test_higher_frequency_and_larger_array_are_better():
    lo = doa_sigma_crb([10.0], [400.0], MIC_OFFSETS, **NO_CLAMP)
    hi = doa_sigma_crb([10.0], [1200.0], MIC_OFFSETS, **NO_CLAMP)
    assert hi == pytest.approx(lo / 3, rel=1e-12)
    assert doa_sigma_crb([10.0], [400.0], 2 * MIC_OFFSETS, **NO_CLAMP) == pytest.approx(lo / 2, rel=1e-12)


def test_no_information_and_clamps():
    cap = math.radians(45.0)
    assert doa_sigma_crb([], [], MIC_OFFSETS) == cap
    assert doa_sigma_crb([np.nan, 0.0], [400.0, 500.0], MIC_OFFSETS) == cap
    assert doa_sigma_crb([0.1], [400.0], MIC_OFFSETS) == cap            # 5 mics x 0.1 < 1: below threshold
    assert doa_sigma_crb([1e9], [1500.0], MIC_OFFSETS) == pytest.approx(math.radians(0.5))
    mid = doa_sigma_crb([30.0], [400.0], MIC_OFFSETS)
    assert math.radians(0.5) < mid < cap


def _flat():
    x = np.linspace(-3000.0, 3000.0, 13)
    return t.make_terrain(x, x.copy(), np.zeros((13, 13)))


def test_station_doa_2d_uses_the_crb_sigma():
    terr = _flat()
    src, st = np.array([1500.0, 900.0, 200.0]), np.array([0.0, 0.0, 2.0])
    lines = [(380.0, 0.5), (760.0, 0.3), (1140.0, 0.2)]
    kw = dict(source_vel=np.array([40.0, 0.0, 0.0]), spectral_lines=lines,
              source_power_w=lw_to_power(75.0), wind_speed=5.0, gs_windscreen_db=15.0)   # unclamped σ (~2.7°)
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    az, db, snr, sig = t.station_doa_2d(terr, a, src, st, return_sigma=True, **kw)
    _, rx = t.terrain_intensity(terr, src, st, rng=b, source_vel=kw["source_vel"], spectral_lines=lines,
                                source_power_w=kw["source_power_w"], return_lines=True)
    amb = t.spl_to_intensity(screened_ambient_spl(5.0, 15.0))   # windscreen on the wind part only
    per = line_snr_db(rx, lambda f: pink_psd(f, amb), 5.0)
    expected = doa_sigma_crb(per["snr_lin"], per["f"], GS_MIC_OFFSETS)
    assert sig == expected and math.radians(0.5) < sig < math.radians(45.0)
    d = src[:2] - st[:2]
    assert az == np.arctan2(d[1], d[0]) + b.normal(0, expected)        # same draw order as before
