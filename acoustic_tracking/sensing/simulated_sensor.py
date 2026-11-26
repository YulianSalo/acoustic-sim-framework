"""Simulated acoustic sensors: per-line onboard beamformer, ground-station DOA.

Reads ground truth (the source position) and the environment (``calculate_3d_intensity``,
``terrain_intensity``, ``FREQS`` from environment/propagation.py): this is the module where
the simulated measurements are made from the true geometry.

- ``estimate_doa_lines`` (onboard array): per received engine line, N = τ_int·Δf snapshots
  at the per-line SNR with the coloured noise covariance of
  ``noise_spectrum.NoiseSpectrumModel.covariance``; Bartlett or Capon.
- ``estimate_doa_gs``: ground-station 3-mic horizontal DOA from pressures over ``FREQS`` and
  a least-squares phase-difference TDOA solve.
- ``station_doa_2d``: ground-station azimuth, level (``terrain_intensity``), ambient-only SNR,
  then one ``rng.normal`` azimuth draw with the CRB bearing std.

Randomness: the injected shared rng; the draw order is fixed. Per used engine line one
uniform phase vector, then two standard-normal arrays; per station the turbulence draws of
``terrain_intensity``, then the azimuth draw.

Notes:
- ``estimate_doa_gs`` always returns zeros: ``calculate_3d_intensity`` returns |p| (real), so
  every phase difference is 0. ``station_doa_2d`` then uses its fallback, the true bearing,
  before the noise draw (the bearing error is the drawn noise).
- ``station_doa_2d`` uses the default ``sigma_e``; the "GCC-PHAT" banner names a
  phase-difference least-squares solve.
"""
from __future__ import annotations

import numpy as np
from acoustic_tracking.environment.propagation import calculate_3d_intensity
from acoustic_tracking.environment.propagation import FREQS
from acoustic_tracking.environment.propagation import terrain_intensity
from acoustic_tracking.sensing.mic_array import (
    SOUND_SPEED,
    MIC_OFFSETS,
    GS_MIC_OFFSETS,
    GS_MIC_PAIRS,
    screened_ambient_spl,
    spl_to_intensity,
)
from acoustic_tracking.sensing.detection import (
    _AZ_GRID,
    _EL_GRID,
    _find_peaks,
    compute_snr_db,
    doa_sigma_crb,
)
from acoustic_tracking.sensing.noise_spectrum import line_snr_db, pink_psd

# ─────────────────────────────────────────────────────────────────
# Per-line beamformer with physical snapshots and coloured noise
# ─────────────────────────────────────────────────────────────────

_SCAN_DIRS = np.stack(np.meshgrid(_AZ_GRID, _EL_GRID), axis=-1).reshape(-1, 2)   # (el-major, az)
_SCAN_UNIT = np.stack([np.cos(_SCAN_DIRS[:, 1]) * np.cos(_SCAN_DIRS[:, 0]),
                       np.cos(_SCAN_DIRS[:, 1]) * np.sin(_SCAN_DIRS[:, 0]),
                       np.sin(_SCAN_DIRS[:, 1])], axis=1)


def _scan_map(R: np.ndarray, offsets: np.ndarray, freq: float, mode: str) -> np.ndarray:
    """Bartlett (sᴴRs) or Capon (1/sᴴR⁻¹s) map on the _EL_GRID × _AZ_GRID grid (vectorised;
    same steering convention as detection._steering_vector)."""
    S = np.exp(-1j * (2.0 * np.pi * freq / SOUND_SPEED) * (_SCAN_UNIT @ offsets.T))   # (G, M)
    W = R if mode == "bartlett" else np.linalg.inv(R)
    q = np.real(np.einsum("gm,mn,gn->g", S.conj(), W, S))
    p = q if mode == "bartlett" else 1.0 / np.maximum(q, 1e-30)
    return p.reshape(len(_EL_GRID), len(_AZ_GRID))


def estimate_doa_lines(source_pos: np.ndarray, array_center: np.ndarray, rx_lines,
                       noise_cov_fn, n_snap: int, rng: np.random.Generator, *,
                       offsets: np.ndarray = MIC_OFFSETS, n_lines: int = 4,
                       mode: str = "bartlett") -> np.ndarray:
    """3-D DOA unit vector from per-line snapshots with physical SNR and noise coherence.

    Per received line (f_obs, I) (``terrain_intensity(..., return_lines=True)``): noise
    covariance Q = ``noise_cov_fn(f_obs)`` (W/m² per bin, M×M; ``NoiseSpectrumModel.covariance``),
    ``n_snap`` snapshots (``detection.n_snapshots(τ_int, Δf)``), each
        x(t) = √I · a(d̂) · e^{jφ_t} + L·w(t),   Q = L·Lᴴ,  w ~ CN(0, I),  φ_t ~ U[0, 2π),
    with the far-field steering a at f_obs toward the true source. The ``n_lines`` lines with
    the highest per-line SNR (I over trace(Q)/M) are used. The sample covariance is divided by
    the per-microphone noise power trace(Q)/M (the processor's noise-floor estimate, assumed
    exact), so the incoherent sum over lines is SNR-weighted. Capon: diagonal loading 1 (the
    noise floor), needed because N < M at the default N = 1. Zero vector without lines.

    Draws per used line, in SNR order: n_snap uniform phases, then 2·M·n_snap normals.
    """
    if mode not in ("bartlett", "capon"):
        raise ValueError(f"mode must be 'bartlett' or 'capon', got {mode!r}")
    d_vec = np.asarray(source_pos, float) - np.asarray(array_center, float)
    dist = float(np.linalg.norm(d_vec))
    if not rx_lines or dist < 1e-6:
        return np.zeros(3)
    d_hat = d_vec / dist
    m = offsets.shape[0]
    cands = []
    for f_obs, inten in rx_lines:
        if not (f_obs > 0 and inten > 0):
            continue
        Q = np.asarray(noise_cov_fn(f_obs))
        sig2 = float(np.real(np.trace(Q))) / m
        cands.append((inten / max(sig2, 1e-300), f_obs, inten, Q, sig2))
    if not cands:
        return np.zeros(3)
    cands.sort(key=lambda c: c[0], reverse=True)
    P_total = np.zeros((len(_EL_GRID), len(_AZ_GRID)))
    for _, f_obs, inten, Q, sig2 in cands[:n_lines]:
        a = np.exp(-1j * (2.0 * np.pi * f_obs / SOUND_SPEED) * (offsets @ d_hat))
        phi = rng.uniform(0.0, 2.0 * np.pi, n_snap)
        w = (rng.standard_normal((m, n_snap)) + 1j * rng.standard_normal((m, n_snap))) / np.sqrt(2.0)
        Qh = 0.5 * (Q + Q.conj().T)
        L = np.linalg.cholesky(Qh + 1e-9 * sig2 * np.eye(m))
        X = np.sqrt(inten) * a[:, None] * np.exp(1j * phi)[None, :] + L @ w
        R = (X @ X.conj().T) / n_snap / max(sig2, 1e-300)
        if mode == "capon":
            R = R + np.eye(m)
        P_total += _scan_map(R, offsets, f_obs, mode)
    peaks = _find_peaks(P_total, _AZ_GRID, _EL_GRID, n_peaks=1)
    if not peaks:
        return np.zeros(3)
    az, el, _ = peaks[0]
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


# ─────────────────────────────────────────────────────────────────
# Ground station DOA — GCC-PHAT TDOA (unchanged, used by ground_stations.py)
# ─────────────────────────────────────────────────────────────────

def estimate_doa_gs(source_pos: np.ndarray, array_center: np.ndarray) -> np.ndarray:
    """Estimate horizontal DOA via 3-mic equilateral-triangle array (GCC-PHAT).

    Used by ground_stations.py for TDOA triangulation.
    Returns a unit direction vector (horizontal, z=0).
    """
    mic_pos = array_center + GS_MIC_OFFSETS

    pressures = np.zeros((3, len(FREQS)), dtype=complex)
    for m in range(3):
        for fi, f in enumerate(FREQS):
            _, p = calculate_3d_intensity(f, source_pos, mic_pos[m])
            pressures[m, fi] = p

    D = np.zeros((len(GS_MIC_PAIRS), 3))
    tau = np.zeros(len(GS_MIC_PAIRS))
    for k, (i, j) in enumerate(GS_MIC_PAIRS):
        D[k] = GS_MIC_OFFSETS[i] - GS_MIC_OFFSETS[j]
        tdoa_sum = 0.0
        for fi, f in enumerate(FREQS):
            dphi = np.angle(pressures[i, fi] * np.conj(pressures[j, fi]))
            tdoa_sum += dphi / (2 * np.pi * f)
        tau[k] = tdoa_sum / len(FREQS)

    n, _, _, _ = np.linalg.lstsq(D, SOUND_SPEED * tau, rcond=None)
    n_horiz = np.linalg.norm(n[:2])
    if n_horiz > 1e-12:
        return np.array([n[0] / n_horiz, n[1] / n_horiz, 0.0])
    return np.zeros(3)


def station_doa_2d(terrain, rng, source_pos, station_pos,
                   atmo=None, source_vel=None, wind_speed=5.0,
                   source_strength=0.01, spectral_lines=None,
                   gs_windscreen_db=15.0, source_power_w=None, return_sigma=False,
                   bin_hz=5.0):
    """Estimate horizontal DOA from a ground station toward the source.

    Returns (azimuth_rad, intensity_dB, snr_dB), plus the bearing std sigma_rad used
    for the noise draw when *return_sigma* is True. *source_power_w* (W) is forwarded
    to terrain_intensity (None = monopole ``source_strength``). Neither option changes the rng draws.
    Angular noise is derived from the physical SNR model.
    Ground stations have no self-noise -- only ambient noise.

    Parameters
    ----------
    spectral_lines : list of (freq_Hz, weight) or None
        Engine spectral fingerprint forwarded to terrain_intensity.
        If None, falls back to the flat 150-250 Hz default band.
    gs_windscreen_db : float
        Wind-noise reduction from outdoor windscreens (dB).
        Standard acoustic surveillance stations use 15–20 dB windscreens
        (foam ball or cylindrical screens) as per IEC 61672 field practice.
        Default 15 dB.
    bin_hz : float
        Analysis bin width (Hz) = 1/τ_int (default 5 Hz = 1/0.2 s, the simulation step).

    Bearing std: ``doa_sigma_crb`` from the per-line SNR (each received
    engine line against the ambient noise as a pink PSD in one ``bin_hz`` bin) and the
    3-mic station geometry. The returned ``snr`` is
    still the broadband ratio (triangulation weights, logs). Same rng draws as before.
    """
    doa = estimate_doa_gs(source_pos, station_pos)
    doa_norm = np.linalg.norm(doa[:2])
    if doa_norm > 1e-12:
        azimuth = np.arctan2(doa[1], doa[0])
    else:
        d = source_pos[:2] - station_pos[:2]
        azimuth = np.arctan2(d[1], d[0])

    inten, rx_lines = terrain_intensity(terrain, source_pos, station_pos,
                                        atmo=atmo, rng=rng,
                                        source_vel=source_vel,
                                        source_strength=source_strength,
                                        spectral_lines=spectral_lines,
                                        source_power_w=source_power_w,
                                        return_lines=True)
    db = 10 * np.log10(max(inten, 1e-30) / 1e-12)

    # SNR: no self-noise for ground stations; the windscreen reduces only the wind part of the
    # ambient (the background level passes the screen)
    ambient_spl = screened_ambient_spl(wind_speed, gs_windscreen_db)
    ambient_i = spl_to_intensity(ambient_spl)
    snr = compute_snr_db(inten, 0.0, ambient_i)

    per_line = line_snr_db(rx_lines, lambda f: pink_psd(f, ambient_i), bin_hz)
    sigma_rad = doa_sigma_crb(per_line["snr_lin"], per_line["f"], GS_MIC_OFFSETS)
    azimuth += rng.normal(0, sigma_rad)
    if return_sigma:
        return azimuth, db, snr, sigma_rad
    return azimuth, db, snr
