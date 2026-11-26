"""Spectral platform noise at the airborne array and per-line SNR.

The broadband models in ``mic_array.py`` give each noise source as one total SPL with no
spectrum, and ``detection.compute_snr_db`` compares that total with the tonal engine signal.
This module keeps those calibrated totals and spreads each over the analysis band
[``F_LO``, ``F_HI``] with a spectral shape, giving a power spectral density (PSD, W/m²/Hz).
The SNR of an engine line is then the line intensity over the noise in one analysis bin
of width ``bin_hz`` (= 1/τ_int) at the observed line frequency.

Shapes (each normalised to 1 over the band; per-Hz density):
- Wing trailing-edge noise (TBL-TE): log-normal in frequency around the BPM peak,
  St = f·δ*/U = 0.02·M^(−0.6) (Brooks, Pope & Marcolini 1989, NASA RP-1218), δ* = the BPM
  airfoil trailing-edge displacement thickness (tripped, α = 0; ``bpm_dstar_tripped``).
  Width ``wing_sigma_dec`` (0.35 decade ≈ −18 dB one decade from the peak) approximates the
  BPM A-shape (within ±2.4 dB at 370-1300 Hz, 20-80 m/s).
- Microphone flow noise (turbulent boundary-layer wall pressure): Goody (2004) spectrum,
  Φ ∝ (ωδ/U)² / [((ωδ/U)^0.75 + 0.5)^3.7 + (1.1·R_T^(−0.57)·ωδ/U)^7], δ = 0.37·x·Re_x^(−0.2)
  at x = ``x_mic`` (distance of the microphone from the leading edge), R_T = (δ/U)·u_τ²/ν,
  c_f = 0.0592·Re_x^(−0.2). Goody M., AIAA J. 42(9), 2004, 1788-1794.
- Rotor noise after ANC (broadband residue): log-normal around ``rotor_peak_hz`` with
  ``rotor_sigma_dec``. ASSUMPTION (no source in the project yet); tonal blade-passing
  residue is not modelled.
- Ambient noise: pink (equal power per octave), density ∝ 1/f.
- Microphone self-noise: ``mic_self_noise_db`` dB(A) (data-sheet SNR re 94 dB;
  25 dB(A) for a 69 dB(A)-SNR MEMS mic such as the Infineon IM69D130), taken as flat over
  20 Hz-20 kHz (A-weighting ignored), so the analysis band holds (F_HI - F_LO)/19 980 of it.
  Independent per microphone (white). Far below the platform noise; kept for completeness.

Totals per source are the existing ``mic_array`` SPL functions, unchanged. The analysis
band is assumed to be the band those totals refer to.

Spatial coherence across the microphones. Each source has a
coherence matrix Γ (M×M, Hermitian, mean diagonal 1); the per-bin noise covariance at one
frequency is Q(f) = Σ_c PSD_c(f)·Δf·Γ_c(f), so trace(Q)/M equals the scalar noise of
``line_snr_db``.
- Rotor residue after ANC: ``rotor_coherent_fraction`` ρ of it is coherent: mutually
  incoherent point sources at the lift-rotor hubs ``rotor_positions`` (near-field spherical
  waves, e^{-jkr}/r), the rest spatially white. ρ = 1 is the fully coherent worst case. Hub positions
  are an ASSUMPTION (quadplane, booms ±0.6 m, 0.15 m above the array); the array is not rotated.
- Ambient: 3-D isotropic diffuse field, Γ_ij = sin(k·r_ij)/(k·r_ij) (Cook et al. 1955).
- Wing trailing-edge and microphone flow noise: spatially white. Flow noise is incoherent at
  0.2–0.4 m; for the wing (a distributed span source) it is an ASSUMPTION.

Imports numpy and ``sensing.mic_array`` only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from acoustic_tracking.sensing.mic_array import (SOUND_SPEED, ambient_noise_spl, flow_noise_spl,
                                                 rotor_self_noise_spl, spl_to_intensity,
                                                 wing_aero_noise_spl)

F_LO = 20.0            # Hz, analysis band (lower edge)
F_HI = 10_000.0        # Hz, analysis band (upper edge)
NU_AIR = 1.5e-5        # m²/s, kinematic viscosity of air
C_AIR = SOUND_SPEED    # m/s, for the Mach number in the BPM peak
_LN10 = math.log(10.0)
_GRID = np.logspace(np.log10(F_LO), np.log10(F_HI), 801)     # normalisation grid


def _lognormal_density(f, f_peak: float, sigma_dec: float) -> np.ndarray:
    """Per-Hz density, Gaussian in log10(f) around f_peak, integral 1 over [F_LO, F_HI]."""
    f = np.asarray(f, dtype=float)
    u, up = np.log10(f), math.log10(max(f_peak, 1e-9))
    lo, hi = math.log10(F_LO), math.log10(F_HI)
    z = sigma_dec * math.sqrt(2.0 * math.pi) * 0.5 * (
        math.erf((hi - up) / (sigma_dec * math.sqrt(2.0)))
        - math.erf((lo - up) / (sigma_dec * math.sqrt(2.0))))
    g = np.exp(-0.5 * ((u - up) / sigma_dec) ** 2) / max(z, 1e-300)
    return g / (f * _LN10)


def _pink_density(f) -> np.ndarray:
    """Per-Hz density ∝ 1/f, integral 1 over [F_LO, F_HI]."""
    f = np.asarray(f, dtype=float)
    return 1.0 / (f * math.log(F_HI / F_LO))


def pink_psd(f, total_intensity: float) -> np.ndarray:
    """Pink PSD (W/m²/Hz) with *total_intensity* (W/m²) over [F_LO, F_HI] (e.g. ground-station ambient)."""
    return total_intensity * _pink_density(np.clip(np.asarray(f, dtype=float), F_LO, F_HI))


def _goody_raw(f, airspeed: float, x_mic: float) -> np.ndarray:
    """Unnormalised Goody (2004) wall-pressure spectrum shape at frequency f (Hz)."""
    f = np.asarray(f, dtype=float)
    re_x = max(airspeed * x_mic / NU_AIR, 1.0)
    delta = 0.37 * x_mic * re_x ** -0.2
    cf = 0.0592 * re_x ** -0.2
    u_tau = airspeed * math.sqrt(cf / 2.0)
    r_t = (delta / airspeed) * u_tau ** 2 / NU_AIR
    w = 2.0 * np.pi * f * delta / airspeed
    return 3.0 * w ** 2 / ((w ** 0.75 + 0.5) ** 3.7 + (1.1 * r_t ** -0.57 * w) ** 7)


def _goody_density(f, airspeed: float, x_mic: float) -> np.ndarray:
    """Goody shape as a per-Hz density, integral 1 over [F_LO, F_HI]."""
    z = np.trapezoid(_goody_raw(_GRID, airspeed, x_mic), _GRID)
    return _goody_raw(f, airspeed, x_mic) / max(z, 1e-300)


def diffuse_coherence(f: float, offsets, sound_speed: float = SOUND_SPEED) -> np.ndarray:
    """3-D isotropic diffuse-field coherence Γ_ij = sinc(k·r_ij) (real, unit diagonal)."""
    p = np.asarray(offsets, dtype=float)
    r = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
    return np.sinc(2.0 * f * r / sound_speed)           # np.sinc(x) = sin(πx)/(πx), πx = k·r


def rotor_coherence(f: float, offsets, rotor_positions, coherent_fraction: float,
                    sound_speed: float = SOUND_SPEED) -> np.ndarray:
    """Rotor-residue coherence: ρ·(Σ_r g_r g_rᴴ, normalised to mean diagonal 1) + (1 − ρ)·I.

    g_r,m = e^{-jk·d_rm}/d_rm, d_rm = |q_r − p_m|: equal-power, mutually incoherent point
    sources at the hubs q_r (near field). The 1/d level differences between microphones stay.
    """
    p = np.asarray(offsets, dtype=float)
    m = p.shape[0]
    rho = float(np.clip(coherent_fraction, 0.0, 1.0))
    q = np.asarray(rotor_positions, dtype=float).reshape(-1, 3)
    if rho == 0.0 or q.shape[0] == 0:
        return np.eye(m, dtype=complex)
    k = 2.0 * np.pi * f / sound_speed
    d = np.linalg.norm(q[:, None, :] - p[None, :, :], axis=-1)       # (R, M)
    g = np.exp(-1j * k * d) / np.maximum(d, 1e-3)
    coh = g.T @ g.conj()                                              # Σ_r g_r g_rᴴ, (M, M)
    coh /= np.real(np.trace(coh)) / m
    return rho * coh + (1.0 - rho) * np.eye(m)


def bpm_dstar_tripped(chord: float, re_c: float) -> float:
    """BPM trailing-edge displacement thickness δ* (m), tripped boundary layer, zero angle of attack.

    Brooks, Pope & Marcolini 1989 (NASA RP-1218), eq. (3): δ*/c = 0.0601·Re_c^−0.114 for
    Re_c ≤ 3·10⁵, else 10^(3.411 − 1.5397·lg Re_c + 0.1059·(lg Re_c)²).
    """
    re_c = max(re_c, 1.0)
    if re_c <= 3.0e5:
        return 0.0601 * re_c ** -0.114 * chord
    lg = math.log10(re_c)
    return 10.0 ** (3.411 - 1.5397 * lg + 0.1059 * lg * lg) * chord


def wing_te_peak_hz(airspeed: float, chord: float) -> float:
    """BPM TBL-TE peak frequency (Hz): St = f·δ*/U = 0.02·M^-0.6 with the BPM airfoil δ* (tripped, α = 0).

    A turbulent flat-plate δ* = 0.046·c·Re^-0.2 (0.60 mm at 20 m/s, c = 0.15 m, 3.8× thinner
    than BPM's 2.24 mm) would put the peak at 3.7 kHz instead of 1.0 kHz and the wing PSD
    9-10 dB too low at the engine lines. With the BPM δ* the log-normal (``wing_sigma_dec`` 0.35) is within ±2.4 dB of the BPM spectrum
    shape at 370-1300 Hz for 20-80 m/s.
    """
    v = max(airspeed, 1e-3)
    re_c = max(v * chord / NU_AIR, 1.0)
    dstar = bpm_dstar_tripped(chord, re_c)
    st = 0.02 * (v / C_AIR) ** -0.6
    return st * v / dstar


@dataclass(frozen=True)
class NoiseSpectrumModel:
    """Platform noise PSD at the airborne array. Totals: the ``mic_array`` SPL models.

    Defaults: SimConfig values for the totals (4 rotors, 75 dB at 45 m/s hover tip speed,
    ANC 15 dB, wing 62 dB at 20 m/s, windscreen 6 dB, ambient 35 dB); geometry: wing chord
    0.15 m (``wing_aero_noise_spl`` docstring), microphone 0.3 m behind the leading edge
    (assumption); rotor residue peak 1 kHz, 0.5 decade (assumption). Coherence: rotor
    hubs ``rotor_positions`` (m, array frame; assumption), coherent fraction ρ = 1, ambient
    diffuse (``ambient_diffuse``; False = white).
    """
    n_rotors: int = 4
    base_self_noise_spl: float = 75.0
    hover_tip_speed: float = 45.0
    noise_cancellation_db: float = 15.0
    wing_aero_ref_spl: float = 62.0
    wing_aero_ref_speed: float = 20.0
    windscreen_reduction_db: float = 6.0
    base_ambient_spl: float = 35.0
    chord: float = 0.15
    x_mic: float = 0.3
    wing_sigma_dec: float = 0.35
    rotor_peak_hz: float = 1000.0
    rotor_sigma_dec: float = 0.5
    rotor_positions: tuple = ((0.6, 0.6, 0.15), (-0.6, 0.6, 0.15),
                              (-0.6, -0.6, 0.15), (0.6, -0.6, 0.15))
    rotor_coherent_fraction: float = 1.0
    ambient_diffuse: bool = True
    mic_self_noise_db: float = 25.0
    lift_rotors_stopped: bool = False   # quadplane cruise: lift rotors parked, rotor term = 0

    def coherence(self, f: float, offsets) -> dict[str, np.ndarray]:
        """Coherence matrix Γ (M×M, mean diagonal 1) per source at frequency *f* (Hz)."""
        m = np.asarray(offsets).shape[0]
        eye = np.eye(m, dtype=complex)
        return {"rotor": rotor_coherence(f, offsets, self.rotor_positions,
                                         self.rotor_coherent_fraction),
                "wing": eye, "flow": eye, "mic": eye,
                "ambient": (diffuse_coherence(f, offsets).astype(complex)
                            if self.ambient_diffuse else eye)}

    def covariance(self, f: float, airspeed: float, wind_speed: float, offsets,
                   bin_hz: float) -> np.ndarray:
        """Per-bin noise covariance Q (W/m², M×M) at *f*: Σ_c PSD_c(f)·bin_hz·Γ_c(f).

        trace(Q)/M = PSD_total(f)·bin_hz, the noise of ``line_snr_db``.
        """
        psd = self.psd(np.array([f]), airspeed, wind_speed)
        coh = self.coherence(float(np.clip(f, F_LO, F_HI)), offsets)
        return sum(float(psd[c][0]) * float(bin_hz) * coh[c] for c in coh)

    def totals(self, airspeed: float, wind_speed: float) -> dict[str, float]:
        """Total intensity (W/m²) per source, from the broadband mic_array models."""
        rotor = max(rotor_self_noise_spl(airspeed, self.n_rotors, self.base_self_noise_spl,
                                         self.hover_tip_speed) - self.noise_cancellation_db, 0.0)
        return {
            "rotor": 0.0 if self.lift_rotors_stopped else spl_to_intensity(rotor),
            "wing": (spl_to_intensity(wing_aero_noise_spl(airspeed, self.wing_aero_ref_spl,
                                                          self.wing_aero_ref_speed))
                     if airspeed >= 1.0 else 0.0),
            "flow": (spl_to_intensity(flow_noise_spl(airspeed, self.windscreen_reduction_db))
                     if airspeed >= 1.0 else 0.0),
            "ambient": spl_to_intensity(ambient_noise_spl(wind_speed, self.base_ambient_spl)),
            "mic": spl_to_intensity(self.mic_self_noise_db) * (F_HI - F_LO) / (20_000.0 - 20.0),
        }

    def psd(self, f, airspeed: float, wind_speed: float) -> dict[str, np.ndarray]:
        """PSD (W/m²/Hz) per source and ``"total"`` at frequencies *f* (Hz)."""
        f = np.clip(np.asarray(f, dtype=float), F_LO, F_HI)
        tot = self.totals(airspeed, wind_speed)
        out = {"rotor": tot["rotor"] * _lognormal_density(f, self.rotor_peak_hz, self.rotor_sigma_dec),
               "ambient": tot["ambient"] * _pink_density(f),
               "mic": np.full_like(f, tot["mic"] / (F_HI - F_LO))}
        if airspeed >= 1.0:
            out["wing"] = tot["wing"] * _lognormal_density(
                f, wing_te_peak_hz(airspeed, self.chord), self.wing_sigma_dec)
            out["flow"] = tot["flow"] * _goody_density(f, airspeed, self.x_mic)
        else:
            out["wing"] = np.zeros_like(f)
            out["flow"] = np.zeros_like(f)
        out["total"] = out["rotor"] + out["wing"] + out["flow"] + out["ambient"] + out["mic"]
        return out


def line_snr_db(lines, noise_psd_fn, bin_hz: float) -> dict[str, float]:
    """Per-line SNR of received engine lines.

    ``lines``: ``[(f_obs_Hz, intensity_W_m2), ...]`` (e.g. ``terrain_intensity(...,
    return_lines=True)``); ``noise_psd_fn(f) -> W/m²/Hz``; ``bin_hz``: analysis bin width
    (1/τ_int). SNR_n = I_n / (PSD(f_n)·bin_hz).

    Returns ``{"combined": dB, "best": dB, "best_hz": Hz, "snr_lin": array, "f": array}``:
    combined = 10·lg Σ SNR_n (the output SNR of an optimally weighted incoherent sum over
    known lines); best = the strongest single line; ``snr_lin``/``f`` = per-line linear SNR
    and frequency (for ``detection.doa_sigma_crb``). -inf / NaN / empty without lines.
    """
    if not lines:
        return {"combined": float("-inf"), "best": float("-inf"), "best_hz": float("nan"),
                "snr_lin": np.zeros(0), "f": np.zeros(0)}
    f = np.array([fl for fl, _ in lines], dtype=float)
    i = np.array([il for _, il in lines], dtype=float)
    n = np.asarray(noise_psd_fn(f), dtype=float) * float(bin_hz)
    snr = np.where(n > 0, i / np.maximum(n, 1e-300), np.inf)
    k = int(np.argmax(snr))
    tot = float(np.sum(snr))
    return {"combined": 10.0 * math.log10(tot) if tot > 0 else float("-inf"),
            "best": 10.0 * math.log10(snr[k]) if snr[k] > 0 else float("-inf"),
            "best_hz": float(f[k]), "snr_lin": snr, "f": f}
