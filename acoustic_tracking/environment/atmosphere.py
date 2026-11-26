"""Atmosphere: ISA profile, absorption, turbulence, refraction, ducting.

Physically based effects that modulate acoustic intensity along a
source→observer path:

1. **ISA atmospheric profile** — temperature, pressure, density, humidity,
   and sound speed as functions of altitude (ICAO Standard Atmosphere +
   exponential humidity decay).

2. **Atmospheric absorption** — ISO 9613-1:1993 molecular relaxation model
   for O₂ and N₂, giving a frequency- and altitude-dependent absorption
   coefficient α(f, T, h_r, p) in dB/m.

3. **Turbulence scintillation** — Kolmogorov-theory log-amplitude variance
   σ²_χ, producing random intensity fluctuations that increase with
   frequency and path length.

4. **Refraction shadow zone** — power-law wind profile plus the
   temperature-dependent sound speed give the effective sound speed c_eff(z)
   along the path; with an upward-refracting gradient (upwind and/or
   temperature lapse) a ray-theory shadow distance follows, and receivers
   beyond it get a fixed shadow loss (Embleton 1996; Salomons 2001).

5. **Thermal ducting** — inversion ducting gain (Wilson 2003; Salomons 2001).

``total_atmospheric_attenuation_db`` combines 2-5 for one frequency (3 only if an ``rng`` is given).

Used by ``propagation.terrain_intensity`` and ``simulation.setup_scenario``.

Notes: no hidden module state, but not pure: turbulence draws
from the caller's ``rng`` (the shared simulation RNG) and ``AtmosphericProfile``
is mutable (weather refresh updates it in place). Scalar inputs only for
several functions (``max``, ``float``, ``if``). ``SOUND_SPEED`` (343.0 m/s, nominal) is the
one sound speed of ``environment/`` (``propagation`` imports it); ``AtmosphericProfile.sound_speed``
gives c(T) (effective sound speed, sound travel times). Unused ``T_C``
in ``_molar_humidity``.
"""
from __future__ import annotations

import numpy as np

SOUND_SPEED = 343.0   # m/s, nominal sound speed of environment/ (one value; sensing has its own)


# ═══════════════════════════════════════════════════════════════
# 1. ISA ATMOSPHERIC PROFILE
# ═══════════════════════════════════════════════════════════════
#
# ICAO Standard Atmosphere (troposphere, h < 11 km):
#   T(h) = T₀ − L·h          L = 6.5 K/km
#   p(h) = p₀·(T/T₀)^(g/(L·R))
#   ρ(h) = p / (R·T)
#   c(h) = √(γ·R·T)
#
# Humidity: exponential decay with scale height ~2 km
#   h_r(z) = h_r0 · exp(−z / H_q)

# Sea-level reference values
T0 = 288.15          # K    (15 °C)
P0 = 101.325         # kPa
RHO0 = 1.225         # kg/m³
LAPSE_RATE = 0.0065  # K/m  (6.5 K/km)
G = 9.80665          # m/s²
R_AIR = 287.058      # J/(kg·K) specific gas constant for dry air
GAMMA = 1.4          # ratio of specific heats

# Humidity parameters
DEFAULT_HUMIDITY_SEA_LEVEL = 60.0   # % relative humidity at sea level
HUMIDITY_SCALE_HEIGHT = 2000.0      # m — typical moisture scale height

# Refraction shadow zone (section 6)
SHADOW_LOSS_DB = 15.0               # dB, shadow-zone excess attenuation; 10–20 dB measured (Embleton 1996)


class AtmosphericProfile:
    """ISA atmosphere with configurable ground-level humidity, wind, and thermal gradient."""

    def __init__(self, ground_elevation=0.0,
                 humidity_sea_level=DEFAULT_HUMIDITY_SEA_LEVEL,
                 wind_speed_ref=5.0, wind_dir_deg=270.0,
                 wind_ref_height=10.0, wind_power_exp=0.14,
                 turbulence_Cn2=1e-14,
                 temp_lapse_rate_K_per_m=LAPSE_RATE,
                 inversion_height_m=300.0,
                 shadow_loss_db=SHADOW_LOSS_DB):
        """
        Parameters
        ----------
        ground_elevation : float
            Terrain elevation at the site (m ASL). Used to convert AGL → ASL.
        humidity_sea_level : float
            Relative humidity at sea level (%).
        wind_speed_ref : float
            Reference wind speed at *wind_ref_height* (m/s).
        wind_dir_deg : float
            Wind direction in degrees (meteorological: 270 = from west).
        wind_ref_height : float
            Height above ground for the reference wind speed (m).
        wind_power_exp : float
            Power-law exponent for the wind profile.
            ~0.10 open water, ~0.14 open terrain, ~0.22 suburban, ~0.33 urban.
        turbulence_Cn2 : float
            Structure constant of the acoustic refractive-index fluctuations.
            Typical range: 1e-16 (calm night) to 1e-12 (strong convection).
        temp_lapse_rate_K_per_m : float
            Vertical temperature gradient.  Used in T(h) = T_ground − rate·h.
            Positive = normal lapse (T falls with altitude, upward refraction).
            Negative = temperature inversion (T rises with altitude, ducting).
            Typical values:
              +0.009  Pasquill A  (superadiabatic, midday strong sun)
              +0.005  Pasquill C  (moderate lapse)
              +0.001  Pasquill D  (near-neutral)
              -0.002  Pasquill E  (slight surface inversion)
              -0.004  Pasquill F  (strong inversion, clear calm night)
        inversion_height_m : float
            Thickness of the surface inversion layer (m AGL).
            Only relevant when temp_lapse_rate_K_per_m < 0.
            Typical: 200–300 m (strong) to 600 m (slight inversion).
        shadow_loss_db : float
            Excess attenuation (dB, ≥ 0) for a receiver beyond the ray-theory
            shadow distance (``refraction_shadow_db``). Measured shadow-zone
            losses: 10–20 dB, limited by turbulent scattering (Embleton 1996;
            Salomons 2001); default 15 dB, 10 / 20 dB as a sensitivity.
        """
        self.ground_elev = ground_elevation
        self.h_r0 = humidity_sea_level
        self.wind_speed_ref = wind_speed_ref
        self.wind_dir_rad = np.radians(wind_dir_deg)
        self.wind_ref_h = wind_ref_height
        self.wind_power = wind_power_exp
        self.Cn2 = turbulence_Cn2
        self.temp_lapse_rate_K_per_m = temp_lapse_rate_K_per_m
        self.inversion_height_m = inversion_height_m
        self.shadow_loss_db = shadow_loss_db

    # ── Thermodynamic state ────────────────────────────────────

    def temperature(self, h_asl):
        """Temperature (K) at altitude h_asl (m ASL).

        Uses the instance temp_lapse_rate_K_per_m so that daytime lapse
        and night-time inversions produce physically correct sound speeds.
        """
        return T0 - self.temp_lapse_rate_K_per_m * h_asl

    def pressure(self, h_asl):
        """Pressure (kPa) at altitude h_asl (m ASL).

        Uses the instance lapse rate so that non-standard atmospheres
        (inversions, superadiabatic) are internally consistent with
        temperature() and sound_speed().  Isothermal case (L ≈ 0) falls
        back to the barometric formula to avoid division by zero.
        """
        T = self.temperature(h_asl)
        L = self.temp_lapse_rate_K_per_m
        if abs(L) < 1e-6:
            return P0 * np.exp(-G * h_asl / (R_AIR * T0))
        return P0 * (T / T0) ** (G / (L * R_AIR))

    def density(self, h_asl):
        """Air density (kg/m³) at altitude h_asl (m ASL)."""
        return self.pressure(h_asl) * 1000 / (R_AIR * self.temperature(h_asl))

    def sound_speed(self, h_asl):
        """Adiabatic sound speed c (m/s) at altitude h_asl."""
        return np.sqrt(GAMMA * R_AIR * self.temperature(h_asl))

    def humidity(self, h_asl):
        """Relative humidity (%) at altitude h_asl.

        Exponential decay from sea-level value with ~2 km scale height,
        clamped to [1, 100] %.
        """
        return float(np.clip(
            self.h_r0 * np.exp(-h_asl / HUMIDITY_SCALE_HEIGHT), 1.0, 100.0
        ))

    # ── Wind ───────────────────────────────────────────────────

    def wind_speed(self, h_agl):
        """Wind speed (m/s) at height *h_agl* above ground (power-law)."""
        h_agl = max(h_agl, 0.1)
        return self.wind_speed_ref * (h_agl / self.wind_ref_h) ** self.wind_power

    def wind_cos(self, propagation_dir_rad):
        """cos of the angle between the propagation direction and the wind vector.

        ``propagation_dir_rad`` is a math angle (``atan2(dy, dx)``: from +x = east,
        counter-clockwise); ``wind_dir_rad`` is the meteorological FROM-direction
        (from north, clockwise). The wind blows toward east·(−sin φ_w) + north·(−cos φ_w),
        so the projection on (cos θ, sin θ) is −sin(φ_w + θ): +1 downwind, −1 upwind.
        """
        return -np.sin(self.wind_dir_rad + propagation_dir_rad)

    def effective_sound_speed(self, h_asl, propagation_dir_rad):
        """Effective sound speed = c(T) + wind component along propagation (see ``wind_cos``)."""
        h_agl = max(h_asl - self.ground_elev, 0.1)
        c = self.sound_speed(h_asl)
        w = self.wind_speed(h_agl)
        return c + w * self.wind_cos(propagation_dir_rad)

    def effective_gradient(self, z_agl, propagation_dir_rad):
        """Mean effective sound-speed gradient (1/s) of the layer [0, z_agl] above ground.

        (c_eff(z) − c_eff(0)) / z with c(T) from the lapse rate and the power-law wind
        (u(0) = 0): thermal part −(dc/dT)·L, wind part u(z)/z·cos. Negative = upward
        refraction. ``z_agl`` is clamped to ≥ 0.1 m.
        """
        z = max(float(z_agl), 0.1)
        dc_thermal = (self.sound_speed(self.ground_elev + z) - self.sound_speed(self.ground_elev)) / z
        return dc_thermal + self.wind_speed(z) / z * self.wind_cos(propagation_dir_rad)


# ═══════════════════════════════════════════════════════════════
# 2. ATMOSPHERIC ABSORPTION — ISO 9613-1:1993
# ═══════════════════════════════════════════════════════════════
#
# Pure-tone attenuation coefficient α (dB/m) from molecular
# relaxation of O₂ and N₂ in humid air.

def _molar_humidity(h_r, T, p):
    """Convert relative humidity (%) → molar concentration of water vapour h.

    Uses the simplified saturation-pressure formula from ISO 9613-1 Annex B.
    """
    # Saturation vapour pressure (kPa) — ISO 9613-1 eq. (B.1)
    T_C = T - 273.15
    p_sat = 101.325 * 10 ** (-6.8346 * (273.16 / T) ** 1.261 + 4.6151)
    h = h_r * (p_sat / p)   # molar concentration (%)
    return max(h, 0.01)      # floor to avoid division by zero


def absorption_coefficient(freq, T, h_r, p):
    """ISO 9613-1 atmospheric absorption coefficient.

    Parameters
    ----------
    freq : float
        Frequency (Hz).
    T : float
        Absolute temperature (K).
    h_r : float
        Relative humidity (%).
    p : float
        Ambient pressure (kPa).

    Returns
    -------
    alpha : float
        Absorption coefficient in **dB/m**.
    """
    p_ref = 101.325   # kPa reference
    T_ref = 293.15    # K reference (20 °C)
    T_rel = T / T_ref
    p_rel = p / p_ref

    h = _molar_humidity(h_r, T, p)

    # Oxygen relaxation frequency (Hz)
    f_rO = p_rel * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))

    # Nitrogen relaxation frequency (Hz)
    f_rN = p_rel * T_rel ** (-0.5) * (
        9.0 + 280.0 * h * np.exp(-4.170 * (T_rel ** (-1.0 / 3.0) - 1.0))
    )

    f2 = freq * freq

    # ISO 9613-1 eq. (1): three terms
    # Term 1: classical + rotational
    alpha_cr = 1.84e-11 * (1.0 / p_rel) * T_rel ** 0.5

    # Term 2: O₂ vibrational relaxation
    alpha_O = 0.01275 * np.exp(-2239.1 / T) * f_rO / (f_rO ** 2 + f2)

    # Term 3: N₂ vibrational relaxation
    alpha_N = 0.1068 * np.exp(-3352.0 / T) * f_rN / (f_rN ** 2 + f2)

    alpha = 8.686 * f2 * (alpha_cr + T_rel ** (-2.5) * (alpha_O + alpha_N))
    return alpha   # dB/m


# ═══════════════════════════════════════════════════════════════
# 3. PATH-INTEGRATED ATMOSPHERIC ABSORPTION
# ═══════════════════════════════════════════════════════════════

def path_absorption_db(freq, atmo, pos_a, pos_b, n_segments=20):
    """Integrate absorption along a straight path through the atmosphere.

    Divides the path into *n_segments* and sums α·Δs at the local
    atmospheric conditions (T, h_r, p) of each segment midpoint.

    Returns total absorption in dB (positive value = loss).
    """
    total_db = 0.0
    seg_vec = (pos_b - pos_a) / n_segments
    seg_len = np.linalg.norm(seg_vec)

    for i in range(n_segments):
        mid = pos_a + (i + 0.5) * seg_vec
        h_asl = mid[2]
        T = atmo.temperature(h_asl)
        h_r = atmo.humidity(h_asl)
        p = atmo.pressure(h_asl)
        total_db += absorption_coefficient(freq, T, h_r, p) * seg_len

    return total_db


# ═══════════════════════════════════════════════════════════════
# 4. TURBULENCE SCINTILLATION — KOLMOGOROV THEORY
# ═══════════════════════════════════════════════════════════════
#
# Log-amplitude variance for a plane wave through Kolmogorov turbulence:
#   σ²_χ = 0.307 · C²_n · k^(7/6) · L^(11/6)
#
# The intensity fluctuation (in dB) is drawn from N(0, σ_I) where
#   σ_I = 4.343 · 2·σ_χ   (conversion from Np to dB, ×2 for intensity)

def turbulence_sigma_db(freq, distance, Cn2):
    """Standard deviation of turbulence-induced intensity fluctuation (dB).

    Parameters
    ----------
    freq : float
        Frequency (Hz).
    distance : float
        Propagation distance (m).
    Cn2 : float
        Structure constant of acoustic refractive-index fluctuations.

    Returns
    -------
    sigma_dB : float
        1-σ intensity fluctuation in dB.
    """
    if distance < 1.0 or Cn2 <= 0:
        return 0.0
    k = 2 * np.pi * freq / SOUND_SPEED
    # Log-amplitude variance (Nepers²)
    sigma2_chi = 0.307 * Cn2 * k ** (7.0 / 6.0) * distance ** (11.0 / 6.0)
    # Convert to intensity dB: σ_I = 4.343 × 2σ_χ
    sigma_db = 4.343 * 2.0 * np.sqrt(sigma2_chi)
    # Cap to physical limit (saturation regime ~6 dB)
    return min(sigma_db, 6.0)


def turbulence_fluctuation_db(freq, distance, Cn2, rng):
    """Sample a single turbulence-induced intensity fluctuation (dB).

    Positive = momentary enhancement, negative = momentary fade.
    """
    sigma = turbulence_sigma_db(freq, distance, Cn2)
    if sigma < 0.01:
        return 0.0
    return float(rng.normal(0.0, sigma))


# ═══════════════════════════════════════════════════════════════
# 5. THERMAL DUCTING / INVERSION REFRACTION
# ═══════════════════════════════════════════════════════════════
#
# Physical basis:
#   A surface-based temperature inversion (T increasing with altitude)
#   causes sound speed to INCREASE with altitude (c ∝ √T).  Sound rays
#   are bent downward → trapped in a near-ground duct → energy follows
#   cylindrical spreading (1/r) instead of spherical (1/r²).
#
#   This can produce 5–15 dB enhancement at ground-level receivers
#   1–10 km from the source, making nighttime surveillance much more
#   effective than daytime.
#
# Model:
#   Effective sound-speed gradient: dc/dz = -0.607 * temp_lapse_rate
#   (positive dc/dz = inversion = downward ray bending = ducting)
#
#   For paths where both endpoints are within the inversion layer
#   (height < inversion_height_m), the intensity enhancement is
#   approximated by the transition from spherical to cylindrical
#   spreading above the duct onset range r_onset = 4 * H_inv.
#
#   Height coupling factors smoothly reduce the effect when source
#   or observer is above the inversion layer.
#
# References:
#   Wilson (2003), "Simple, relaxational models for the acoustical
#   characteristics of atmospheric boundary layers", J. Acoust. Soc. Am.
#
#   Salomons (2001), "Computational Atmospheric Acoustics", §8.3

def thermal_ducting_db(atmo, pos_src, pos_obs) -> float:
    """Thermal refraction intensity correction (dB).

    Returns:
      Positive value (gain)  during temperature inversions (ducting).
      Zero                   otherwise. The lapse (upward-refraction) case is in
                             ``refraction_shadow_db``.

    Parameters
    ----------
    atmo : AtmosphericProfile
    pos_src, pos_obs : np.ndarray (3,) — world coordinates (m)
    """
    # Effective vertical sound-speed gradient (m/s per m height)
    # Positive  → c increases with altitude → downward refraction (ducting)
    # Negative  → c decreases with altitude → upward refraction (lapse)
    dc_dz = -0.607 * atmo.temp_lapse_rate_K_per_m

    r_h = float(np.linalg.norm((pos_obs - pos_src)[:2]))
    if r_h < 50.0 or dc_dz < 1e-6:
        return 0.0

    # Heights above local ground
    z_s = max(pos_src[2] - atmo.ground_elev, 0.0)
    z_r = max(pos_obs[2] - atmo.ground_elev, 0.0)

    # ── Ducting (inversion) ──────────────────────────────────
    H_inv = max(atmo.inversion_height_m, 50.0)

    # Height coupling: both endpoints must be within the inversion
    # layer for full benefit.  Uses smooth exp decay above H_inv.
    f_s = np.exp(-max(z_s - H_inv, 0.0) ** 2 / H_inv ** 2)
    f_r = np.exp(-max(z_r - H_inv, 0.0) ** 2 / H_inv ** 2)
    coupling = f_s * f_r
    if coupling < 0.01:
        return 0.0

    # Duct onset range: ~4× inversion layer height
    r_onset = 4.0 * H_inv
    if r_h <= r_onset:
        return 0.0

    # Enhancement: cylindrical vs spherical spreading (dB)
    #   ΔL = 10·log₁₀(r_h / r_onset)
    enhancement_db = 10.0 * np.log10(r_h / r_onset)
    return float(coupling * np.clip(enhancement_db, 0.0, 15.0))


# ═══════════════════════════════════════════════════════════════
# 6. REFRACTION SHADOW ZONE (wind + temperature, ray theory)
# ═══════════════════════════════════════════════════════════════
#
# With a linear effective sound-speed profile c_eff(z) = c₀ + a·z, rays are
# circular arcs of radius R = c₀/|a|. For a < 0 (upward refraction: upwind
# and/or temperature lapse) the limiting ray grazes the ground; a receiver at
# horizontal distance r > r_s gets no direct or reflected ray (shadow zone):
#
#   r_s = √(2·R_s·h_s) + √(2·R_r·h_r),   R = c₀ / |a|
#
# (Embleton 1996, JASA 100(1) 31-48, Sec. IV; Salomons 2001, Ch. 3). Each leg
# (ground tangent point → source, → receiver) uses the mean gradient of its own
# layer [0, h] (``AtmosphericProfile.effective_gradient``), so a receiver near
# the ground sees the strong near-ground wind shear. A leg with a ≥ 0 has no
# shadow. Beyond r_s the loss is ``shadow_loss_db`` (10–20 dB measured, limited
# by turbulent scattering); no gain is modelled for downward refraction here
# (inversion ducting is section 5). Assumptions (paper): flat ground at the
# profile ground elevation, frequency-independent loss, no penumbra (step at r_s).

def shadow_distance(atmo, pos_src, pos_obs) -> float:
    """Ray-theory shadow-zone distance r_s (m, horizontal) for this path; ``inf`` = no shadow."""
    d = np.asarray(pos_obs[:2], dtype=float) - np.asarray(pos_src[:2], dtype=float)
    if float(np.hypot(d[0], d[1])) < 1.0:
        return float("inf")
    theta = float(np.arctan2(d[1], d[0]))
    c0 = float(atmo.sound_speed(atmo.ground_elev))
    r_s = 0.0
    for z in (pos_src[2] - atmo.ground_elev, pos_obs[2] - atmo.ground_elev):
        h = max(float(z), 0.0)
        a = float(atmo.effective_gradient(h, theta))
        if a >= 0.0:
            return float("inf")
        r_s += np.sqrt(2.0 * (c0 / -a) * h)
    return float(r_s)


def refraction_shadow_db(atmo, pos_src, pos_obs) -> float:
    """Shadow-zone loss (dB, ≥ 0): ``atmo.shadow_loss_db`` beyond ``shadow_distance``, else 0."""
    r_h = float(np.hypot(*(np.asarray(pos_obs[:2], float) - np.asarray(pos_src[:2], float))))
    return float(atmo.shadow_loss_db) if r_h > shadow_distance(atmo, pos_src, pos_obs) else 0.0


# ═══════════════════════════════════════════════════════════════
# 7. COMBINED ATMOSPHERIC EFFECT
# ═══════════════════════════════════════════════════════════════

def total_atmospheric_attenuation_db(freq, atmo, pos_src, pos_obs, rng=None):
    """Compute the total atmospheric effect on intensity for one frequency.

    Combines:
      - ISO 9613-1 molecular absorption (deterministic, always a loss)
      - Turbulence scintillation (stochastic fluctuation)
      - Refraction shadow zone, wind + lapse (deterministic, loss)
      - Thermal inversion ducting (deterministic, gain)

    Returns total_dB (positive = loss, negative = net gain).
    """
    dist = np.linalg.norm(pos_src - pos_obs)
    if dist < 1.0:
        return 0.0

    # 1. Molecular absorption (path-integrated)
    a_abs = path_absorption_db(freq, atmo, pos_src, pos_obs)

    # 2. Turbulence fluctuation
    a_turb = 0.0
    if rng is not None:
        a_turb = turbulence_fluctuation_db(freq, dist, atmo.Cn2, rng)

    # 3. Refraction shadow zone (wind + temperature gradient)
    a_shadow = refraction_shadow_db(atmo, pos_src, pos_obs)

    # 4. Thermal inversion ducting
    a_thermal = thermal_ducting_db(atmo, pos_src, pos_obs)

    # Absorption and shadow are losses; ducting is a gain; turbulence ±
    return a_abs + a_turb + a_shadow - a_thermal
