"""Propagation: received acoustic field from a source at receivers.

Source→receiver intensity with these propagation effects: monopole
spherical spreading, Doppler shift, source directivity, knife-edge
diffraction (terrain shadow), atmospheric effects (``atmosphere``) and
Level-2 terrain multipath. LOS: ``terrain.check_los``. Terrain terms are
exclusive: LOS paths get multipath, NLOS paths get
knife-edge diffraction only.

Terrain multipath (Level-2 ray tracing), per source→observer pair:

1. Direct path: the monopole model (``calculate_3d_intensity``).
2. Single-bounce rays via specular image source: ``N_BOUNCE_SAMPLES``
   candidate points along the horizontal projection, lifted to the
   terrain surface; a point is kept if both sub-paths have LOS
   (``_los_clear``, 30 samples vs 100 in ``check_los``). Per point: path
   length r_total = r1 + r2, reflection coefficient R(θ), reflected
   complex pressure summed with the direct path.
3. Intensity factor |p_total / p_direct|², clamped to [0.01, 6.0].

Delany-Bazley ground, flow resistivity σ_e (Pa·s/m²), grazing angle θ:

    Z_n = 1 + 9.08 (f/σ_e)^{-0.75} + j 11.9 (f/σ_e)^{-0.73}
    R(θ) = (Z_n sin θ − 1) / (Z_n sin θ + 1)

Typical σ_e: dense urban asphalt 300 000, compacted soil 500 000,
agricultural field 200 000 (default), grass / lawn 100 000, snow 30 000.

Cost: max 1 bounce, 8 candidates per pair, recomputed for every
spectral line (no caching).

Public functions used by the simulation: ``terrain_intensity``, ``doppler_shift_ratio``,
``emission_time``, ``lw_to_power``, ``calculate_3d_intensity``, ``FREQS``.

``SOUND_SPEED`` comes from ``atmosphere`` (one value for ``environment/``). Ground
reflection is modelled by Delany-Bazley in ``multipath_pressure_factor`` only.

Notes: turbulence draws from the caller's ``rng`` (the shared simulation RNG); two LOS
samplers (``_los_clear``, 30 samples; ``check_los``, 100 samples).
"""
from __future__ import annotations

import numpy as np

from acoustic_tracking.environment.atmosphere import SOUND_SPEED

# Ground flow resistivity for agricultural / grass terrain (Pa·s/m²)
SIGMA_E_DEFAULT = 200_000.0

# Number of candidate reflection points along the horizontal projection
N_BOUNCE_SAMPLES = 8

# Minimum grazing angle to consider a reflection valid (radians)
MIN_GRAZING_ANGLE = np.radians(1.0)


# ── Delany-Bazley reflection coefficient ─────────────────────

def _reflection_coefficient(freq: float, grazing_angle: float,
                             sigma_e: float = SIGMA_E_DEFAULT) -> complex:
    """Angle-dependent complex reflection coefficient (Delany-Bazley).

    Parameters
    ----------
    freq : float
        Frequency (Hz).
    grazing_angle : float
        Grazing angle at the ground (radians, measured from horizontal).
    sigma_e : float
        Effective flow resistivity (Pa·s/m²).
    """
    X = freq / sigma_e
    # Delany-Bazley normalised impedance
    Zn = complex(1.0 + 9.08 * X ** (-0.75),
                 11.9  * X ** (-0.73))
    sin_g = np.sin(max(grazing_angle, MIN_GRAZING_ANGLE))
    denom = Zn * sin_g + 1.0
    if abs(denom) < 1e-12:
        return complex(-1.0, 0.0)
    return (Zn * sin_g - 1.0) / denom


# ── Sub-path LOS check (fast version) ────────────────────────

def _los_clear(terrain, pos_a: np.ndarray, pos_b: np.ndarray,
               n: int = 30) -> bool:
    """Fast LOS check with fewer samples for sub-path validation."""
    ts = np.linspace(0.0, 1.0, n)[1:-1]
    for ti in ts:
        p = pos_a + ti * (pos_b - pos_a)
        if terrain.terrain_z(p[0], p[1]) > p[2]:
            return False
    return True


# ── Candidate reflection points ───────────────────────────────

def _reflection_candidates(terrain, source_pos: np.ndarray,
                            obs_pos: np.ndarray,
                            n: int = N_BOUNCE_SAMPLES) -> list[np.ndarray]:
    """Sample terrain surface along the source-observer horizontal projection.

    Returns a list of 3-D points on the terrain surface.  We include all
    samples where the terrain elevation is below both source and observer
    (i.e., a downward-going + upward-going path is geometrically possible).
    The validity of each sub-path is then checked by `_los_clear`.
    """
    candidates = []
    min_z = min(source_pos[2], obs_pos[2])
    for t in np.linspace(0.05, 0.95, n):
        px = source_pos[0] + t * (obs_pos[0] - source_pos[0])
        py = source_pos[1] + t * (obs_pos[1] - source_pos[1])
        gz = terrain.terrain_z(px, py)
        # Valid reflection point: terrain must be below both endpoints
        if gz < min_z:
            candidates.append(np.array([px, py, gz]))
    return candidates


# ── Grazing angle at a reflection point ──────────────────────

def _grazing_angle(incident_pos: np.ndarray, reflect_pos: np.ndarray) -> float:
    """Grazing angle (radians) of incident ray at reflection point."""
    d = reflect_pos - incident_pos
    horiz = np.linalg.norm(d[:2])
    if horiz < 1e-9:
        return np.pi / 2
    return abs(np.arctan2(abs(d[2]), horiz))


# ── Main multipath factor function ───────────────────────────

def multipath_pressure_factor(terrain, freq: float,
                               source_pos: np.ndarray,
                               obs_pos: np.ndarray,
                               sigma_e: float = SIGMA_E_DEFAULT,
                               n_candidates: int = N_BOUNCE_SAMPLES) -> float:
    """Intensity multiplication factor from terrain multipath (ray tracing).

    Computes |p_total / p_direct|² where p_total includes the direct path
    plus all valid single-bounce terrain reflections.

    Parameters
    ----------
    terrain : TerrainModel
    freq : float
        Frequency (Hz).
    source_pos, obs_pos : np.ndarray (3,)
    sigma_e : float
        Ground flow resistivity (Pa·s/m²).
    n_candidates : int
        Number of candidate reflection points to evaluate.

    Returns
    -------
    factor : float
        |p_total / p_direct|² — multiplicative factor on intensity.
        Clamped to [0.01, 6.0].
    """
    r_d = float(np.linalg.norm(obs_pos - source_pos))
    if r_d < 1e-6:
        return 1.0

    k = 2.0 * np.pi * freq / SOUND_SPEED

    # Direct path = reference (complex amplitude = 1.0 at unit distance,
    # scaled by 1/r_d — but we track ratios so p_direct = 1.0)
    p_total = complex(1.0, 0.0)

    candidates = _reflection_candidates(terrain, source_pos, obs_pos,
                                        n_candidates)

    for p_r in candidates:
        # Sub-path 1: source → reflection point
        r1 = float(np.linalg.norm(p_r - source_pos))
        if r1 < 0.5:
            continue
        if not _los_clear(terrain, source_pos, p_r):
            continue

        # Sub-path 2: reflection point → observer
        r2 = float(np.linalg.norm(obs_pos - p_r))
        if r2 < 0.5:
            continue
        if not _los_clear(terrain, p_r, obs_pos):
            continue

        # Grazing angle (minimum of the two sub-path angles)
        g1 = _grazing_angle(source_pos, p_r)
        g2 = _grazing_angle(obs_pos, p_r)
        grazing = min(g1, g2)

        R = _reflection_coefficient(freq, grazing, sigma_e)

        # Path length difference (total reflected vs direct)
        r_total = r1 + r2
        delta_r = r_total - r_d

        # Complex pressure ratio: (r_d / r_total) × R × exp(ik·Δr)
        # The r_d/r_total factor accounts for spherical spreading along
        # the longer reflected path relative to the direct path.
        p_reflected = R * (r_d / r_total) * np.exp(1j * k * delta_r)
        p_total += p_reflected

    factor = float(abs(p_total) ** 2)
    return float(np.clip(factor, 0.01, 6.0))


import numpy as np
def calculate_3d_intensity(freq, source_pos, obs_pos, source_strength=0.01):
    """
    Calculate 3D sound intensity vectors from a point source to a set of observation points.
    
    Args:
        freq: Sound frequency in Hz.
        source_pos: Source position [x, y, z].
        obs_pos: Observation positions [N_obs, 3].
        source_strength: Source strength (acoustic power normalization).
    
    Returns:
        intensity_vec: Time-averaged intensity vectors [N_obs, 3].
        p_rms: RMS pressure [N_obs].
    """
    c = SOUND_SPEED
    rho = 1.21
    omega = 2 * np.pi * freq
    k = omega / c
    
    # Calculate vector from source to each observation point
    r_vec = np.array(obs_pos) - np.array(source_pos)
    r = np.linalg.norm(r_vec, axis=-1)
    r = np.where(r == 0, 1e-9, r) # Avoid division by zero
    
    # Unit direction vector
    r_expanded = np.expand_dims(r, axis=-1)
    n_vec = r_vec / r_expanded
    
    # Complex Pressure p
    p_complex = (1j * rho * omega * source_strength / (4 * np.pi * r)) * np.exp(-1j * k * r)
    
    # Complex Particle Velocity Vector u
    p_exp = np.expand_dims(p_complex, axis=-1)
    u_complex_vec = (p_exp / (rho * c)) * (1 - 1j/(k * r_expanded)) * n_vec
    
    # Time-averaged Intensity Vector I = 0.5 * Re{p * conj(u)}
    intensity_vec = 0.5 * np.real(p_exp * np.conj(u_complex_vec))
    
    return intensity_vec, np.abs(p_complex) / np.sqrt(2)
from acoustic_tracking.environment.atmosphere import total_atmospheric_attenuation_db
from acoustic_tracking.environment.terrain import check_los

# ── Frequency band (flat-band fallback when no spectral lines are given) ─────────────────

FREQ_LOW, FREQ_HIGH, N_FREQ = 150.0, 250.0, 11
FREQS = np.linspace(FREQ_LOW, FREQ_HIGH, N_FREQ)

# Default flat-band spectral lines (equal weight); overridden by engine_signature
_DEFAULT_SPECTRAL_LINES = [(float(f), 1.0 / N_FREQ) for f in FREQS]


# ── LOS & diffraction ─────────────────────────────────────────

def barrier_attenuation_db(obstruction_height, freq, distance):
    """Maekawa knife-edge diffraction attenuation (dB), capped at 25 dB."""
    if obstruction_height <= 0:
        return 0.0
    N = 2 * obstruction_height ** 2 * freq / (SOUND_SPEED * distance)
    return min(10 * np.log10(3 + 20 * max(N, 0)), 25.0)


# ── Doppler shift ─────────────────────────────────────────────

def doppler_shift_ratio(source_vel, obs_vel, source_pos, obs_pos):
    """Observed-to-emitted frequency ratio from the relativistic Doppler effect.

    f_obs / f_src = (c − v_obs·n̂) / (c − v_src·n̂)

    where n̂ points from source toward observer.

    Parameters
    ----------
    source_vel, obs_vel : np.ndarray (3,) or None
        Velocity vectors (m/s).  If either is None returns 1.0.
    source_pos, obs_pos : np.ndarray (3,)
        Positions.

    Returns
    -------
    ratio : float
        f_obs / f_src.  >1 = blue-shift (approach), <1 = red-shift (recede).
    """
    if source_vel is None or obs_vel is None:
        return 1.0
    d = obs_pos - source_pos
    dist = np.linalg.norm(d)
    if dist < 1e-6:
        return 1.0
    n_hat = d / dist
    v_src_r = np.dot(source_vel, n_hat)   # positive = moving toward observer
    v_obs_r = np.dot(obs_vel, n_hat)      # positive = moving toward source
    denom = max(SOUND_SPEED - v_src_r, 1.0)
    return (SOUND_SPEED - v_obs_r) / denom


def emission_time(position_at, t_rx, rcv_pos, sound_speed=SOUND_SPEED,
                  tol_s=1e-6, max_iter=50):
    """Emission time t_e of the sound received at ``rcv_pos`` at ``t_rx``.

    Solves t_e = t_rx − |x_s(t_e) − x_r| / c by fixed-point iteration from t_e = t_rx
    (a contraction for a subsonic source: factor ≤ |v|/c). ``position_at(t)`` is the
    source path (it must accept t < 0 if the receiver is far at the start). Straight
    ray, one sound speed (free field; refraction changes the travel time by < 1 %).
    """
    rcv = np.asarray(rcv_pos, dtype=float)
    t_e = float(t_rx)
    for _ in range(max_iter):
        t_new = t_rx - float(np.linalg.norm(position_at(t_e) - rcv)) / sound_speed
        if abs(t_new - t_e) < tol_s:
            return t_new
        t_e = t_new
    return t_e


def convective_amplification(source_vel, source_pos, obs_pos):
    """Intensity factor of a moving point monopole: (1 − M_r)^−2.

    M_r = v_src·n̂ / c, n̂ from the source toward the observer; source motion only (a moving
    observer in still air changes the received frequency, not the pressure amplitude).
    Point-monopole result (Dowling 1976, JFM, "Convective amplification of real simple
    sources"); a real body gives at least (1 − M_r)^−3 there, and the literature disagrees
    on the exponent: the paper states 2-3 as a sensitivity. Same guards as
    ``doppler_shift_ratio``.
    Returns 1.0 for ``source_vel`` None or coincident points.
    """
    if source_vel is None:
        return 1.0
    d = obs_pos - source_pos
    dist = np.linalg.norm(d)
    if dist < 1e-6:
        return 1.0
    v_src_r = np.dot(source_vel, d / dist)
    return (SOUND_SPEED / max(SOUND_SPEED - v_src_r, 1.0)) ** 2


# ── Source directivity ────────────────────────────────────────

def source_directivity_db(source_pos, obs_pos):
    """Source directivity correction (dB): omnidirectional, 0 dB.

    The spectral lines are engine firing orders (exhaust/intake of a piston
    engine), not rotor tones, so the source is modelled as omnidirectional
    (stated assumption of the paper). The function is the directivity hook of
    ``terrain_intensity``.
    """
    return 0.0


# ── Source power (sound power level L_W) ──────────────────────
_I_REF = 1e-12        # W (also W/m²): reference for L_W and intensity levels
_RHO_Q = 1.21         # kg/m³: the density used by calculate_3d_intensity
_C_Q = SOUND_SPEED    # m/s: the sound speed used by calculate_3d_intensity


def lw_to_power(lw_db):
    """Sound power level L_W (dB re 1 pW) -> acoustic power W (W)."""
    return _I_REF * 10.0 ** (lw_db / 10.0)


def monopole_strength_for_power(power_w, freq):
    """Monopole volume-velocity amplitude q (m³/s) that radiates *power_w* at *freq*.

    For p = jρωq/(4πr)·e^{-jkr} (``calculate_3d_intensity``) the radiated power is
    W = ρ ω² q² / (8π c), so q = sqrt(8π c W / (ρ ω²)). Same c and ρ as
    ``calculate_3d_intensity``, so the far-field intensity is W / (4π r²).
    """
    omega = 2.0 * np.pi * max(freq, 1e-6)
    return float(np.sqrt(8.0 * np.pi * _C_Q * power_w / (_RHO_Q * omega ** 2)))


# ── Terrain-aware intensity ────────────────────────────────────

def terrain_intensity(terrain, source_pos, obs_pos,
                      atmo=None, rng=None,
                      source_vel=None, obs_vel=None,
                      source_strength=0.01,
                      spectral_lines=None,
                      sigma_e=200_000.0,
                      source_power_w=None,
                      return_lines=False):
    """Multi-frequency weighted intensity with all propagation effects.

    ``return_lines`` (bool): also return the per-line contributions
    ``[(f_obs_Hz, intensity_W_m2), ...]`` (Doppler-shifted frequency at the receiver and
    the line's share of the result: their sum equals the returned intensity). Same loop,
    same rng draws; the intensity is unchanged.

    ``source_power_w`` (W, optional): when given, every spectral line radiates this
    power (q per line from ``monopole_strength_for_power``) and ``source_strength`` is
    ignored; the lines are combined as a weighted mean, so the result is the intensity
    of a source with L_W = 10·lg(W₀ / 1 pW). ``None``: one monopole strength
    ``source_strength`` for all lines.

    Parameters
    ----------
    terrain : TerrainModel
    source_pos, obs_pos : np.ndarray (3,)
    atmo : AtmosphericProfile or None
    rng : np.random.Generator or None
    source_vel, obs_vel : np.ndarray (3,) or None
        Velocity vectors for the Doppler shift; ``source_vel`` also sets the convective
        amplification. ``source_vel`` given and ``obs_vel`` None = receiver at rest.
    source_strength : float
        Monopole source strength.
    spectral_lines : list of (freq_Hz, weight) or None
        Engine spectral fingerprint.
    sigma_e : float
        Ground flow resistivity for Delany-Bazley multipath model (Pa·s/m²).
        200 000 = agricultural field (default).
        100 000 = grass/lawn, 300 000 = compacted soil.
    """
    dist = np.linalg.norm(source_pos - obs_pos)
    if dist < 1e-6:
        return (1e10, []) if return_lines else 1e10

    is_clear, obstruction_h = check_los(terrain, source_pos, obs_pos)

    # Doppler ratio (constant across band for a single time step). A moving source and no
    # obs_vel = receiver at rest
    if source_vel is not None and obs_vel is None:
        obs_vel = np.zeros(3)
    doppler_r = doppler_shift_ratio(source_vel, obs_vel, source_pos, obs_pos)
    amp = convective_amplification(source_vel, source_pos, obs_pos)

    # Source directivity correction (constant across band)
    directivity_db = 0.0
    if source_vel is not None:
        directivity_db = source_directivity_db(source_pos, obs_pos)

    lines = spectral_lines if spectral_lines is not None else _DEFAULT_SPECTRAL_LINES

    total = 0.0
    total_weight = 0.0
    per_line = []
    for f_emit, weight in lines:
        # Doppler: observer detects f_obs = f_emit * doppler_r
        f_obs = f_emit * max(doppler_r, 0.01)

        q_line = (monopole_strength_for_power(source_power_w, f_emit)
                  if source_power_w is not None else source_strength)
        I_vec, _ = calculate_3d_intensity(f_emit, source_pos, obs_pos,
                                          source_strength=q_line)
        I_mag = float(np.linalg.norm(I_vec))

        # Convective amplification, source motion only
        I_mag *= amp

        atten_db = 0.0

        # Knife-edge diffraction (terrain shadow)
        if not is_clear:
            atten_db += barrier_attenuation_db(obstruction_h, f_obs, dist)

        # Atmospheric effects (absorption is frequency-dependent — key for
        # high-frequency resonance components at 650–700 Hz)
        if atmo is not None:
            atten_db += total_atmospheric_attenuation_db(
                f_obs, atmo, source_pos, obs_pos, rng=rng,
            )

        # Source directivity
        atten_db -= directivity_db

        if atten_db != 0.0:
            I_mag *= 10 ** (-atten_db / 10)

        # Terrain multipath — Level-2 ray tracing, LOS paths only: the factor is |p_total / p_direct|², relative to a direct
        # path; under NLOS that path is blocked and the knife-edge
        # diffraction above is the only terrain term (no stacking of ground
        # and barrier terms, as in ISO 9613-2).
        if source_vel is not None and is_clear:
            I_mag *= multipath_pressure_factor(
                terrain, f_obs, source_pos, obs_pos, sigma_e=sigma_e
            )

        total       += weight * I_mag
        total_weight += weight
        if return_lines:
            per_line.append((float(f_obs), weight * I_mag))

    mean = total / max(total_weight, 1e-30)
    if return_lines:
        norm = 1.0 / max(total_weight, 1e-30)
        return mean, [(f, i * norm) for f, i in per_line]
    return mean
