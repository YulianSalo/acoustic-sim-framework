"""Detection kernels: beamformer scan, DOA peaks, SNR, bearing statistics (no ground truth).

Scan grid: ``_AZ_GRID`` -180..178 deg and ``_EL_GRID`` -60..88 deg, 2 deg steps (180 x 75).
``_steering_vector``: far-field steering vector; ``_find_peaks`` returns up to n maxima of a
power map with a +-3-cell null window.
``compute_snr_db``: signal over rotor (after ANC) + wing + ambient + flow noise, 100 dB when
the noise is below 1e-30.
``doa_sigma_crb`` (white noise, direction mean), ``n_snapshots`` (N = τ_int·Δf),
``array_gains_db`` (Bartlett, MVDR against coherence Γ) and ``doa_crb`` (stochastic CRB for
azimuth and elevation in coloured noise at a given direction).

The DOA estimators that synthesise snapshots from the true source position live in
sensing/simulated_sensor.py. Imports numpy and ``sensing.mic_array`` (``SOUND_SPEED``) only.
"""
from __future__ import annotations

import numpy as np

from acoustic_tracking.sensing.mic_array import SOUND_SPEED

# Scan grids — 2° step gives ≈2° angular resolution
_AZ_GRID = np.radians(np.arange(-180, 180, 2))   # 180 points
_EL_GRID = np.radians(np.arange(-60,   90, 2))   #  75 points


# ─────────────────────────────────────────────────────────────────
# Core: steering vector
# ─────────────────────────────────────────────────────────────────

def _steering_vector(offsets: np.ndarray, freq: float,
                     az: float, el: float) -> np.ndarray:
    """Complex steering vector for a far-field look direction (az, el).

    d̂ = [cos(el)·cos(az), cos(el)·sin(az), sin(el)]
    s_k = exp(-j · 2π·f/c · (p_k · d̂))

    Parameters
    ----------
    offsets : (K, 3) mic positions relative to array centre
    freq    : Hz
    az, el  : azimuth / elevation in radians
    """
    cos_el = np.cos(el)
    d_hat = np.array([cos_el * np.cos(az),
                      cos_el * np.sin(az),
                      np.sin(el)], dtype=float)
    phase = (2.0 * np.pi * freq / SOUND_SPEED) * (offsets @ d_hat)
    return np.exp(-1j * phase)          # (K,)


# ─────────────────────────────────────────────────────────────────
# Core: peak extraction from power map
# ─────────────────────────────────────────────────────────────────

def _find_peaks(P: np.ndarray, az_grid: np.ndarray, el_grid: np.ndarray,
                n_peaks: int = 1) -> list[tuple[float, float, float]]:
    """Extract up to n_peaks dominant (az, el, power) from a 2-D power map.

    Uses simple nulling with a ±3-cell exclusion window to avoid duplicate
    reporting of the same lobe.
    """
    P_work = P.copy()
    results: list[tuple[float, float, float]] = []

    for _ in range(n_peaks):
        idx = int(np.argmax(P_work))
        ei, ai = np.unravel_index(idx, P_work.shape)
        pwr = float(P_work[ei, ai])
        if pwr < 1e-30:
            break
        results.append((float(az_grid[ai]), float(el_grid[ei]), pwr))
        # Null neighbourhood
        ei0 = max(0, ei - 3);  ei1 = min(P_work.shape[0], ei + 4)
        ai0 = max(0, ai - 3);  ai1 = min(P_work.shape[1], ai + 4)
        P_work[ei0:ei1, ai0:ai1] = 0.0

    return results


# ── 4. Combined SNR (quadplane-aware) ────────────────────────

def compute_snr_db(signal_intensity: float,
                   self_noise_intensity: float,
                   ambient_intensity: float,
                   wing_noise_intensity: float = 0.0,
                   flow_noise_intensity: float = 0.0) -> float:
    """Signal-to-noise ratio in dB.

    Noise floor = cancellable self-noise (after ANC) + wing aero noise
                  (NOT cancellable) + ambient + microphone flow noise.

    Parameters
    ----------
    signal_intensity : float
        Acoustic signal intensity at the follower (W/m^2).
    self_noise_intensity : float
        Rotor self-noise AFTER ANC cancellation (W/m^2).
    ambient_intensity : float
        Ambient / environmental noise (W/m^2).
    wing_noise_intensity : float
        Wing aerodynamic noise -- added directly without ANC reduction.
    flow_noise_intensity : float
        Turbulent boundary-layer flow noise at microphone membranes.
        Speed-dependent; NOT cancellable. Only relevant for follower UAV.
    """
    noise_total = (self_noise_intensity + ambient_intensity
                   + wing_noise_intensity + flow_noise_intensity)
    if noise_total < 1e-30:
        return 100.0
    ratio = max(signal_intensity, 1e-30) / noise_total
    return 10.0 * np.log10(ratio)


# ── 6. DOA sigma from per-line SNR (Cramér-Rao bound) ──

def doa_sigma_crb(snr_lin, freqs, mic_offsets, *, n_snap: float = 1.0,
                  sound_speed: float = SOUND_SPEED, sigma_min_deg: float = 0.5,
                  sigma_max_deg: float = 45.0, min_array_snr: float = 1.0) -> float:
    """Bearing std (rad) from the per-line SNR, the line frequencies and the array geometry.

    The processing gain enters once, through the per-line SNR in its analysis bin
    (``noise_spectrum.line_snr_db``); no broadband SNR or fixed TDOA frequency is used.

    Single far-field source, stochastic/conditional model at high SNR (Stoica & Nehorai 1989;
    Van Trees 2002, Optimum Array Processing, ch. 8): for line n with wavenumber k_n = 2πf_n/c,
    per-microphone per-bin SNR s_n and N snapshots, the Fisher information on the bearing θ is
        J_n = 2·N·s_n·k_n² · Σ_m (p_m·u⊥ − mean_m(p_m·u⊥))²,
    with p_m the microphone offsets (horizontal x, y) and u⊥ the unit vector across the
    bearing. Lines are independent: J = Σ J_n, σ = 1/sqrt(J). The geometry term is taken as
    the mean over directions (½·trace of the centred offset scatter matrix), which is exact
    for the isotropic X-array and the triangle.

    Validity: the bound needs the array output SNR (N·M·Σ s_n) above ~0 dB; below
    ``min_array_snr`` the bearing carries no information and σ = ``sigma_max_deg``. The result
    is clamped to [``sigma_min_deg``, ``sigma_max_deg``] (calibration floor, no-information cap).
    Spatial aliasing and elevation dependence are not modelled.
    """
    s = np.asarray(snr_lin, dtype=float)
    f = np.asarray(freqs, dtype=float)
    p = np.asarray(mic_offsets, dtype=float)[:, :2]
    lo, hi = np.radians(sigma_min_deg), np.radians(sigma_max_deg)
    ok = np.isfinite(s) & np.isfinite(f) & (s > 0) & (f > 0)
    if not ok.any():
        return float(hi)
    s, f = s[ok], f[ok]
    m = p.shape[0]
    if n_snap * m * float(np.sum(s)) < min_array_snr:
        return float(hi)
    c = p - p.mean(axis=0)
    geom = 0.5 * float(np.trace(c.T @ c))            # mean over directions of Σ (p·u⊥ − mean)²
    k = 2.0 * np.pi * f / sound_speed
    fisher = float(np.sum(2.0 * n_snap * s * k * k)) * geom
    if fisher <= 0.0:
        return float(hi)
    return float(np.clip(1.0 / np.sqrt(fisher), lo, hi))


# ── 7. Snapshots, array gain and bearing CRB in coloured noise ──

def n_snapshots(tau_int: float, bin_hz: float) -> int:
    """Independent snapshots per line in τ_int with bins of width Δf (non-overlapping FFT
    segments of length 1/Δf): N = max(1, round(τ_int·Δf)). 0.2 s at 5 Hz gives N = 1;
    128 snapshots in 0.2 s would need Δf = 640 Hz bins."""
    return max(1, int(round(float(tau_int) * float(bin_hz))))


def _whiten(gamma: np.ndarray, *vecs: np.ndarray) -> list[np.ndarray]:
    """L⁻¹·v for Γ = L·Lᴴ (Cholesky; a 1e-9 relative ridge keeps a rank-deficient Γ usable)."""
    m = gamma.shape[0]
    g = 0.5 * (gamma + gamma.conj().T)
    lc = np.linalg.cholesky(g + 1e-9 * np.real(np.trace(g)) / m * np.eye(m))
    return [np.linalg.solve(lc, v) for v in vecs]


def array_gains_db(gamma, offsets, freq: float, az: float, el: float) -> tuple[float, float]:
    """Array gain (dB) against noise of coherence Γ (mean diagonal 1) toward (az, el).

    Bartlett / delay-and-sum: AG = M²/(aᴴΓa). MVDR with known Γ (optimum): AG = aᴴΓ⁻¹a.
    White noise: both 10·lg M (7.0 dB for 5 mics). A coherent interferer seen by a small
    aperture gives aᴴΓa ≈ M² and a Bartlett gain near 0 dB.
    """
    gamma = np.asarray(gamma)
    a = _steering_vector(np.asarray(offsets, dtype=float), freq, az, el)
    m = a.size
    bart = m * m / max(float(np.real(a.conj() @ gamma @ a)), 1e-300)
    (aw,) = _whiten(gamma, a)
    mvdr = float(np.real(aw.conj() @ aw))
    return 10.0 * np.log10(bart), 10.0 * np.log10(max(mvdr, 1e-300))


def doa_crb(snr_lin, freqs, gammas, offsets, az: float, el: float, *, n_snap: float = 1.0,
            sound_speed: float = SOUND_SPEED, sigma_min_deg: float = 0.5,
            sigma_max_deg: float = 45.0, min_array_snr: float = 1.0) -> tuple[float, float]:
    """Bearing std (σ_az, σ_el) in rad: stochastic CRB, one far-field source, coloured noise.

    Per line n: per-microphone per-bin SNR s_n (signal power over trace(Q_n)/M), noise
    coherence Γ_n (mean diagonal 1), N snapshots. Whitening ã = L⁻¹a, D̃ = L⁻¹[∂a/∂az, ∂a/∂el]
    with Γ_n = L·Lᴴ; g = ãᴴã (the optimum array gain); P⊥ = I − ããᴴ/g. Fisher matrix (2×2)
        F_n = 2·N·s_n·(s_n·g/(1 + s_n·g))·Re(D̃ᴴ P⊥ D̃)
    (Stoica, Larsson & Gershman 2001, IEEE SPL 8(5); Van Trees 2002, ch. 8), F = Σ F_n. The
    factor s·g/(1+s·g) is the stochastic-model loss at low SNR; for Γ = I, el = 0 and high SNR
    F_az reduces to ``doa_sigma_crb``. The bound assumes a processor that knows Γ (MVDR-like);
    Bartlett ignores Γ and does worse.

    The direction is the true one (simulation; the per-line SNR is already a truth quantity).
    A planar array (all z equal) has ∂a/∂el ∝ sin(el): no elevation information at the horizon,
    and it cannot tell +el from −el (mirror ambiguity, not in a local bound). σ_el is then
    ``sigma_max_deg``. Below ``min_array_snr`` (N·Σ s_n·g_n) both are ``sigma_max_deg``.
    Clamped to [``sigma_min_deg``, ``sigma_max_deg``].
    """
    s = np.asarray(snr_lin, dtype=float)
    f = np.asarray(freqs, dtype=float)
    p = np.asarray(offsets, dtype=float)
    lo, hi = np.radians(sigma_min_deg), np.radians(sigma_max_deg)
    ok = np.isfinite(s) & np.isfinite(f) & (s > 0) & (f > 0)
    if not ok.any():
        return float(hi), float(hi)
    ce, se, ca, sa = np.cos(el), np.sin(el), np.cos(az), np.sin(az)
    dd_az = np.array([-ce * sa, ce * ca, 0.0])
    dd_el = np.array([-se * ca, -se * sa, ce])
    fisher = np.zeros((2, 2))
    out_snr = 0.0
    for i in np.flatnonzero(ok):
        k = 2.0 * np.pi * f[i] / sound_speed
        a = _steering_vector(p, f[i], az, el)
        d = np.stack([-1j * k * (p @ dd_az) * a, -1j * k * (p @ dd_el) * a], axis=1)
        aw, dw = _whiten(np.asarray(gammas[i]), a, d)
        g = float(np.real(aw.conj() @ aw))
        proj = dw - np.outer(aw, aw.conj() @ dw) / g
        out_snr += n_snap * s[i] * g
        fisher += 2.0 * n_snap * s[i] * (s[i] * g / (1.0 + s[i] * g)) * np.real(dw.conj().T @ proj)
    if out_snr < min_array_snr:
        return float(hi), float(hi)
    f_aa, f_ee, f_ae = fisher[0, 0], fisher[1, 1], fisher[0, 1]
    det = f_aa * f_ee - f_ae * f_ae
    if f_ee > 1e-12 * max(f_aa, 1e-300) and det > 1e-12 * f_aa * f_ee:
        var_az, var_el = f_ee / det, f_aa / det
    else:                                            # elevation unobservable: azimuth alone
        var_az, var_el = (1.0 / f_aa if f_aa > 0 else np.inf), np.inf
    sig = lambda v: float(np.clip(np.sqrt(v), lo, hi)) if np.isfinite(v) else float(hi)  # noqa: E731
    return sig(var_az), sig(var_el)
