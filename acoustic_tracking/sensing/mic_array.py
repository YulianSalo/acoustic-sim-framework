"""Microphone array geometry and platform noise at the array (no ground truth).

Geometry: follower 5-mic X-array (``MIC_ARM`` 0.2 m: centre + 4 mics on the diagonals,
``MIC_OFFSETS``, planar array); pyramid variant ``array_offsets`` with the centre mic raised
by ``MIC_CENTRE_HEIGHT`` 0.2 m; ground-station 3-mic triangle (``GS_MIC_ARM`` 0.23 m,
``GS_MIC_OFFSETS``, ``GS_MIC_PAIRS``). ``SOUND_SPEED`` = 343.0 m/s, shared by sensing/detection.py and
sensing/simulated_sensor.py.

Platform noise, each as an SPL (dB) function plus an intensity (W/m^2) wrapper over
``spl_to_intensity`` (``I_REF`` = 1e-12): rotor self-noise (effective tip speed, v^5),
wing trailing-edge noise (v^5), ambient noise (rises with wind), microphone flow noise (v^2).
Equations and references: the function docstrings.

SNR and DOA statistics are in sensing/detection.py. Imports numpy only.

``SOUND_SPEED`` is the sound speed the array processing assumes; ``environment/`` has its own
(``atmosphere.SOUND_SPEED``, same value).
"""
from __future__ import annotations

import numpy as np

# ─────────────────────────────────────────────────────────────────
# Physical constants & array geometry
# ─────────────────────────────────────────────────────────────────

SOUND_SPEED = 343.0

MIC_ARM    = 0.2     # centre-to-outer (m) — constrained by airframe
# Ground-station arm (m, centre to mic; spacing = arm·√3). At a 0.6 m arm
# (spacing 1.04 m, alias-free < 165 Hz) every engine line aliased, and because the lines are
# harmonics of f₁ the multi-line sum kept an exact ghost: a Bartlett beamformer chose it in
# 73-98 % of snapshots at 0.3-1.5 km. At 0.23 m (spacing 0.40 m) f₁ ≤ 431 Hz is alias-free,
# 0 % outliers to 3 km, and the Gaussian CRB bearing model of station_doa_2d is within the
# scan grid ≤ 1.5 km and 1.2-1.6× beyond 2 km (Monte Carlo of the ground-station beamformer).
GS_MIC_ARM = 0.23

# Follower: 5-mic X-array (2-D — resolves front/back ambiguity of linear ULA)
_d = MIC_ARM / np.sqrt(2)
MIC_OFFSETS = np.array([
    [  0,   0, 0],   # m0: centre
    [ _d,  _d, 0],   # m1: front-right
    [-_d,  _d, 0],   # m2: front-left
    [-_d, -_d, 0],   # m3: rear-left
    [ _d, -_d, 0],   # m4: rear-right
], dtype=float)

# Pyramid array: the planar MIC_OFFSETS above cannot tell +el from -el
# (a(az, el) = a(az, -el)) and has no elevation information at the horizon. Raising the
# centre mic by h gives a non-planar 5-mic array: same azimuth accuracy, elevation sign
# resolved. MIC_OFFSETS (planar) is the default ``offsets`` of estimate_doa_lines;
# run_scenario passes the pyramid array_offsets().
MIC_CENTRE_HEIGHT = 0.2   # m, centre mic above the plane of the 4 outer mics (mast)


def array_offsets(arm: float = MIC_ARM, centre_height: float = MIC_CENTRE_HEIGHT) -> np.ndarray:
    """Follower 5-mic array: 4 mics on the diagonals at radius *arm* (z = 0) and the centre
    mic at z = *centre_height* (> 0 above, < 0 below). centre_height = 0 gives MIC_OFFSETS."""
    d = arm / np.sqrt(2)
    return np.array([[0.0, 0.0, centre_height], [d, d, 0.0], [-d, d, 0.0],
                     [-d, -d, 0.0], [d, -d, 0.0]], dtype=float)

# Ground station: 3-mic equilateral triangle
_angles_gs = np.radians([0.0, 120.0, 240.0])
GS_MIC_OFFSETS = np.array([
    [GS_MIC_ARM * np.cos(a), GS_MIC_ARM * np.sin(a), 0.0]
    for a in _angles_gs
], dtype=float)
GS_MIC_PAIRS = [(0, 1), (0, 2), (1, 2)]

# Reference intensity for dB SPL conversion (W/m^2 at 0 dB SPL)
I_REF = 1e-12


# ── 1. Rotor self-noise ───────────────────────────────────────

def rotor_self_noise_spl(airspeed: float,
                         n_rotors: int = 4,
                         base_spl: float = 75.0,
                         hover_tip_speed: float = 45.0) -> float:
    """Sound pressure level (dB SPL) of rotor noise at the mic array.

    For a quadplane: hover_tip_speed ~ 45 m/s (wings reduce rotor load
    at cruise, so rotors spin slower than a pure quad's ~60 m/s).

    Parameters
    ----------
    airspeed : float
        Follower forward airspeed (m/s).
    n_rotors : int
        Number of rotors.
    base_spl : float
        SPL from a single rotor at hover tip speed (dB).
    hover_tip_speed : float
        Rotor tip speed at hover (m/s).  Default 45 m/s for quadplane
        (lower than pure multirotor ~60 m/s due to wing offloading).
    """
    v_eff = np.sqrt(hover_tip_speed ** 2 + airspeed ** 2)
    spl = base_spl + 50.0 * np.log10(max(v_eff, 1.0) / hover_tip_speed)
    spl += 10.0 * np.log10(max(n_rotors, 1))
    return spl


def spl_to_intensity(spl: float) -> float:
    """Convert dB SPL to intensity (W/m^2)."""
    return I_REF * 10.0 ** (spl / 10.0)


# ── 2. Wing aerodynamic noise ─────────────────────────────────

WING_SPEED_EXP = 40.0   # dB per decade of airspeed: BPM 1989 TBL-TE total, 20-80 m/s

def wing_aero_noise_spl(airspeed: float,
                        ref_spl: float = 62.0,
                        ref_speed: float = 20.0) -> float:
    """Trailing-edge broadband noise SPL from the fixed wings.

        SPL = ref_spl + WING_SPEED_EXP * log10(v / ref_speed),   WING_SPEED_EXP = 40

    Calibrated to ~62 dB at 20 m/s for a small quadplane wing (chord ~0.15 m, span ~0.8 m):
    the Brooks-Pope-Marcolini 1989 (NASA RP-1218) TBL-TE total, tripped, α = 0, for a
    microphone ~0.3 m from the trailing edge at 90°.

    Speed exponent: 40, not 50 (the M^5 law alone). In BPM the M^5 factor is offset
    by the Reynolds-number terms (K1 ≈ −9·lg Re_c, δ* ∝ Re_c^−0.11 to Re_c^−0.4), so the band
    total (20 Hz-10 kHz) grows as 42·lg v from 20 to 40 m/s and 38·lg v from 40 to 80 m/s
    (BPM band totals); 40 is the fit over 20-80 m/s. At 80 m/s this gives ~86 dB.

    IMPORTANT: ANC cannot cancel this component.  There is no coherent
    reference signal for aerodynamic trailing-edge noise.

    Parameters
    ----------
    airspeed : float
        Forward airspeed (m/s).
    ref_spl : float
        Reference SPL at ref_speed (dB).
    ref_speed : float
        Reference airspeed for calibration (m/s).
    """
    if airspeed < 1.0:
        return 0.0
    return ref_spl + WING_SPEED_EXP * np.log10(airspeed / ref_speed)


def wing_aero_noise_intensity(airspeed: float,
                               ref_spl: float = 62.0,
                               ref_speed: float = 20.0) -> float:
    """Wing aero noise as intensity (W/m^2)."""
    return spl_to_intensity(wing_aero_noise_spl(airspeed, ref_spl, ref_speed))


# ── 3. Ambient / environmental noise ─────────────────────────

def ambient_noise_spl(wind_speed: float,
                      base_ambient_spl: float = 35.0) -> float:
    """Ambient environmental noise SPL (dB) at the microphone.

    Rural baseline ~35 dB in calm conditions.  Wind adds ~20*log10(v).
    """
    wind_add = 0.0
    if wind_speed > 1.0:
        wind_add = 20.0 * np.log10(wind_speed)
    return base_ambient_spl + wind_add


def screened_ambient_spl(wind_speed: float, windscreen_db: float,
                         base_ambient_spl: float = 35.0) -> float:
    """Ambient SPL (dB) behind a windscreen that reduces only the wind-induced part.

    ``ambient_noise_spl`` = background + wind. The background (``base_ambient_spl``, an
    acoustic field) passes the windscreen; the wind part (total minus background, as
    intensities) is reduced by ``windscreen_db``:
        I = I_bg + max(I_total − I_bg, 0) · 10^(−windscreen_db/10).
    Used by ``station_doa_2d`` (ground stations).
    """
    i_tot = 10.0 ** (ambient_noise_spl(wind_speed, base_ambient_spl) / 10.0)
    i_bg = 10.0 ** (base_ambient_spl / 10.0)
    i = i_bg + max(i_tot - i_bg, 0.0) * 10.0 ** (-windscreen_db / 10.0)
    return float(10.0 * np.log10(i))


def ambient_noise_intensity(wind_speed: float,
                             base_ambient_spl: float = 35.0) -> float:
    """Ambient noise as intensity (W/m^2)."""
    return spl_to_intensity(ambient_noise_spl(wind_speed, base_ambient_spl))


# ── 3b. Flow noise at microphones ────────────────────────────

def flow_noise_spl(airspeed: float,
                   windscreen_reduction_db: float = 6.0) -> float:
    """Turbulent boundary-layer flow noise SPL at a microphone (dB).

    At high airspeed, turbulent pressure fluctuations over the microphone
    membrane create a wideband noise floor independent of external sources.
    This is the dominant in-flight noise problem for any airborne array.

    Model (Corcos 1963, simplified):
        L_flow = L_ref + 20·log10(v / v_ref)

    Calibrated to ~55 dB at 20 m/s for an unshielded MEMS mic
    (matches published data for flush-mounted MEMS in low-turbulence wind
    tunnels at 20 m/s; Gayk et al. 2021, AIAA).

    Velocity scaling: turbulent boundary-layer wall pressure follows the
    Corcos (1963) model, giving p_rms ∝ q = ρv²/2, i.e. p ∝ v².
    In dB (SPL = 20·log10 p/p_ref) this yields a 40·log10(v) slope,
    corresponding to 40 dB per velocity decade.

    A windscreen or acoustic foam cover provides ~6 dB reduction (default).
    A recessed flush-mount design can achieve 10–12 dB reduction.

    Parameters
    ----------
    airspeed : float
        UAV airspeed (m/s).
    windscreen_reduction_db : float
        Mitigation from windscreen / flush mount (dB). Default 6 dB.
    """
    if airspeed < 1.0:
        return 0.0
    V_REF = 20.0
    L_REF = 55.0   # dB SPL at 20 m/s for unshielded MEMS
    spl = L_REF + 40.0 * np.log10(airspeed / V_REF) - windscreen_reduction_db
    return max(spl, 0.0)


def flow_noise_intensity(airspeed: float,
                         windscreen_reduction_db: float = 6.0) -> float:
    """Flow noise as intensity (W/m^2)."""
    return spl_to_intensity(flow_noise_spl(airspeed, windscreen_reduction_db))
