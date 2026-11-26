"""Snapshot count, noise coherence, array gain, coloured-noise CRB, per-line beamformer."""
from __future__ import annotations

import math

import numpy as np
import pytest

from acoustic_tracking.sensing.detection import (array_gains_db, doa_crb, doa_sigma_crb,
                                                 n_snapshots)
from acoustic_tracking.sensing.mic_array import MIC_OFFSETS, SOUND_SPEED
from acoustic_tracking.sensing.noise_spectrum import (NoiseSpectrumModel, diffuse_coherence,
                                                      rotor_coherence)
from acoustic_tracking.sensing.simulated_sensor import estimate_doa_lines

M = len(MIC_OFFSETS)
EYE = np.eye(M)
NO_CLAMP = dict(sigma_min_deg=1e-9, sigma_max_deg=180.0)
HUBS = NoiseSpectrumModel().rotor_positions


def test_n_snapshots():
    assert n_snapshots(0.2, 5.0) == 1
    assert n_snapshots(1.0, 5.0) == 5
    assert n_snapshots(0.2, 640.0) == 128          # 128 snapshots would imply 640 Hz bins
    assert n_snapshots(0.01, 5.0) == 1


def test_diffuse_coherence():
    g = diffuse_coherence(400.0, MIC_OFFSETS)
    assert np.allclose(np.diag(g), 1.0) and np.allclose(g, g.T)
    r = np.linalg.norm(MIC_OFFSETS[1] - MIC_OFFSETS[3])           # 0.4 m
    k = 2 * math.pi * 400.0 / SOUND_SPEED
    assert g[1, 3] == pytest.approx(math.sin(k * r) / (k * r), rel=1e-12)


@pytest.mark.parametrize("f", [200.0, 400.0, 1200.0])
def test_rotor_coherence(f):
    assert np.allclose(rotor_coherence(f, MIC_OFFSETS, HUBS, 0.0), EYE)
    g = rotor_coherence(f, MIC_OFFSETS, HUBS, 1.0)
    assert np.real(np.trace(g)) / M == pytest.approx(1.0)
    assert np.allclose(g, g.conj().T)
    ev = np.linalg.eigvalsh(g)
    assert ev.min() > -1e-12
    assert np.sum(ev > 1e-9 * ev.max()) <= len(HUBS)                # rank <= number of rotors
    half = rotor_coherence(f, MIC_OFFSETS, HUBS, 0.5)
    assert np.allclose(half, 0.5 * g + 0.5 * EYE)


@pytest.mark.parametrize("v", [0.0, 20.0, 60.0])
def test_covariance_trace_matches_scalar_noise(v):
    nm = NoiseSpectrumModel()
    for f in (380.0, 760.0, 1500.0):
        q = nm.covariance(f, v, 5.0, MIC_OFFSETS, 5.0)
        tot = float(nm.psd(np.array([f]), v, 5.0)["total"][0]) * 5.0
        assert np.real(np.trace(q)) / M == pytest.approx(tot, rel=1e-9)
        assert np.allclose(q, q.conj().T)


def test_array_gain_white_and_coherent():
    b, m = array_gains_db(EYE, MIC_OFFSETS, 400.0, 0.3, 0.1)
    assert b == pytest.approx(10 * math.log10(M)) and m == pytest.approx(10 * math.log10(M))
    g = rotor_coherence(400.0, MIC_OFFSETS, HUBS, 1.0)
    for az in np.radians([0.0, 45.0, 120.0]):
        b, m = array_gains_db(g, MIC_OFFSETS, 400.0, az, 0.05)
        assert b < 10 * math.log10(M) - 1.0          # coherent residue costs Bartlett gain
        assert m >= b - 1e-9                          # MVDR is the optimum
    # a single coherent interferer in the look direction: no gain at all
    a = np.exp(-1j * (2 * math.pi * 400.0 / SOUND_SPEED) * (MIC_OFFSETS @ np.array([1.0, 0, 0])))
    b, _ = array_gains_db(np.outer(a, a.conj()) + 1e-6 * EYE, MIC_OFFSETS, 400.0, 0.0, 0.0)
    assert b == pytest.approx(0.0, abs=1e-3)


def test_crb_reduces_to_doa_sigma_crb_in_white_noise():
    s, f, n = 1e7, 400.0, 3.0
    az_s, el_s = doa_crb([s], [f], [EYE], MIC_OFFSETS, 0.7, 0.0, n_snap=n, **NO_CLAMP)
    assert az_s == pytest.approx(doa_sigma_crb([s], [f], MIC_OFFSETS, n_snap=n, **NO_CLAMP), rel=1e-6)
    assert el_s == math.radians(180.0)                # planar array: no elevation info at el = 0


def test_crb_elevation_scaling_and_low_snr_loss():
    s, f = 1e7, 400.0
    a0, _ = doa_crb([s], [f], [EYE], MIC_OFFSETS, 0.2, 0.0, **NO_CLAMP)
    el = math.radians(30.0)
    a30, e30 = doa_crb([s], [f], [EYE], MIC_OFFSETS, 0.2, el, **NO_CLAMP)
    assert a30 == pytest.approx(a0 / math.cos(el), rel=1e-6)
    assert e30 == pytest.approx(a0 / math.sin(el), rel=1e-6)
    # stochastic factor: at s·g = 1 (g = M) the Fisher information halves
    lo = 1.0 / M
    a_lo, _ = doa_crb([lo], [f], [EYE], MIC_OFFSETS, 0.2, 0.0, min_array_snr=0.0, **NO_CLAMP)
    a_det = doa_sigma_crb([lo], [f], MIC_OFFSETS, min_array_snr=0.0, **NO_CLAMP)
    assert a_lo == pytest.approx(a_det * math.sqrt(2.0), rel=1e-6)


def test_crb_caps_and_coloured_noise():
    cap = math.radians(45.0)
    assert doa_crb([], [], [], MIC_OFFSETS, 0.0, 0.0) == (cap, cap)
    assert doa_crb([0.05], [400.0], [EYE], MIC_OFFSETS, 0.0, 0.0) == (cap, cap)   # 5·0.05 < 1
    g = rotor_coherence(400.0, MIC_OFFSETS, HUBS, 1.0)
    w, _ = doa_crb([10.0], [400.0], [EYE], MIC_OFFSETS, 0.3, 0.0, **NO_CLAMP)
    c, _ = doa_crb([10.0], [400.0], [g], MIC_OFFSETS, 0.3, 0.0, **NO_CLAMP)
    assert np.isfinite(c) and c != pytest.approx(w)


def _white(sig2):
    return lambda f: sig2 * EYE


def _err_deg(doa, d_hat):
    return math.degrees(math.acos(float(np.clip(doa @ d_hat, -1.0, 1.0))))


def test_estimate_doa_lines_high_snr_and_determinism():
    src, ctr = np.array([800.0, 300.0, 250.0]), np.zeros(3)
    d_hat = src / np.linalg.norm(src)
    lines = [(380.0, 1e-6), (760.0, 5e-7)]
    for mode in ("bartlett", "capon"):
        a = estimate_doa_lines(src, ctr, lines, _white(1e-10), 1, np.random.default_rng(1), mode=mode)
        b = estimate_doa_lines(src, ctr, lines, _white(1e-10), 1, np.random.default_rng(1), mode=mode)
        assert np.array_equal(a, b)
        mirror = d_hat * np.array([1.0, 1.0, -1.0])
        assert _err_deg(a, mirror) < 3.0          # azimuth and |el| right, sign of el lost


def test_planar_array_reports_negative_elevation():
    """Known limitation: MIC_OFFSETS are all at z = 0, so a(az, el) = a(az, −el);
    the ±el maps tie and _find_peaks takes the first maximum (the grid starts at −60°)."""
    ctr, lines = np.zeros(3), [(380.0, 1e-6)]
    for z in (250.0, -250.0):
        d = estimate_doa_lines(np.array([800.0, 300.0, z]), ctr, lines, _white(1e-10), 1,
                               np.random.default_rng(2))
        assert d[2] < 0.0


def test_estimate_doa_lines_misc():
    src, ctr = np.array([800.0, 300.0, 250.0]), np.zeros(3)
    lines = [(380.0, 1e-6)]
    assert not estimate_doa_lines(src, ctr, [], _white(1.0), 1, np.random.default_rng(0)).any()
    with pytest.raises(ValueError):
        estimate_doa_lines(src, ctr, lines, _white(1.0), 1, np.random.default_rng(0), mode="music")


def test_estimate_doa_lines_draws():
    """Per used line: n_snap uniforms, then 2·M·n_snap normals; at most n_lines lines."""
    src, ctr, n = np.array([500.0, 0.0, 100.0]), np.zeros(3), 3
    lines = [(380.0 * (i + 1), 1e-8) for i in range(6)]
    r = np.random.default_rng(5)
    estimate_doa_lines(src, ctr, lines, _white(1e-10), n, r, n_lines=4)
    ref = np.random.default_rng(5)
    for _ in range(4):
        ref.uniform(0.0, 2 * math.pi, n)
        ref.standard_normal((M, n))
        ref.standard_normal((M, n))
    assert r.random() == ref.random()


def test_bartlett_rmse_near_crb_in_white_noise():
    """Monte Carlo: Bartlett azimuth RMSE vs the CRB at a moderate SNR (σ_CRB ≈ 6°)."""
    f, el = 600.0, math.radians(20.0)
    az0 = math.radians(31.0)
    d_hat = np.array([math.cos(el) * math.cos(az0), math.cos(el) * math.sin(az0), math.sin(el)])
    s = 3.0                                         # per-microphone per-bin SNR
    crb_az, _ = doa_crb([s], [f], [EYE], MIC_OFFSETS, az0, el, n_snap=1, **NO_CLAMP)
    rng = np.random.default_rng(11)
    err = []
    for _ in range(300):
        d = estimate_doa_lines(1000 * d_hat, np.zeros(3), [(f, s)], _white(1.0), 1, rng)
        err.append(math.remainder(math.atan2(d[1], d[0]) - az0, 2 * math.pi))
    rmse = math.sqrt(np.mean(np.square(err)))
    assert 0.7 * crb_az < rmse < 2.0 * crb_az
