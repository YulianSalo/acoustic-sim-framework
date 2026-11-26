"""
Simulation configuration, setup, and main simulation loop.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .metrics_publisher import MetricsPublisher

from dataclasses import dataclass, field
import math
import os
import numpy as np

from acoustic_tracking.environment.terrain import TerrainModel, check_los
from acoustic_tracking.environment.propagation import (terrain_intensity, doppler_shift_ratio, emission_time,
                                                       lw_to_power)
from acoustic_tracking.environment.atmosphere import SOUND_SPEED, AtmosphericProfile
from acoustic_tracking.sensing.simulated_sensor import estimate_doa_lines
from .ground_stations import triangulate_from_stations
from acoustic_tracking.sound_source.models.piston_fixed_wing import EngineSignature, PistonEngineSignature
from acoustic_tracking.fusion.tracking import BearingOnlyEKF
from acoustic_tracking.fusion.gs_tracking import GroundStationTracker, StationBearing
from acoustic_tracking.sensing.noise_spectrum import NoiseSpectrumModel, line_snr_db
from acoustic_tracking.environment.weather import WeatherFetcher
from acoustic_tracking.sensing.mic_array import (
    MIC_ARM,
    array_offsets,
    rotor_self_noise_spl,
    spl_to_intensity,
    ambient_noise_intensity,
    wing_aero_noise_intensity,
    flow_noise_intensity,
)
from acoustic_tracking.sensing.detection import (compute_snr_db,
                                                  doa_crb,
                                                  array_gains_db,
                                                  n_snapshots)
from acoustic_tracking.vehicle.follower.simulated_autopilot import FlightEnvelope, constrain_direction
from acoustic_tracking.fusion.guidance import AltitudeState, OffsetState, altitude_target, blend_direction, observability_offset, search_direction, step_altitude_control
from acoustic_tracking.sound_source.trajectory import (
    source_speed_factory,
    source_altitude_factory,
    build_turn_limited_path,
)
from acoustic_tracking.vehicle.follower.simulated_autopilot import (follower_speed_factory,
    maneuver_speed_factor)


# ── Configuration ──────────────────────────────────────────────

@dataclass
class SimConfig:
    """All tuneable simulation parameters."""
    dt: float = 0.2
    playback_speed: float = 1.0  # 0.0 = max speed; 1.0 = real-time; up to 5.0x
    max_time: float = 600.0
    rendezvous_radius: float = 100.0
    # Acoustic rendezvous thresholds (OR condition — either fires success).
    # rendezvous_db None = derived from the source: the free-field level at
    # rendezvous_radius from a source of engine_signature.source_lw_db
    # (rendezvous_level_db); 110 dB when the signature has no level (monopole source).
    # rendezvous_snr_db was set for the ~155 dB monopole source; with a 111 dB 2-stroke
    # engine the follower SNR stays far below it.
    rendezvous_db: float | None = None # intensity level re 1e-12 W/m²; None = from source L_W
    rendezvous_snr_db: float = 42.0    # SNR above self-noise floor
    follow_db_threshold: float = 30.0
    safety_agl: float = 30.0
    max_agl: float = 1500.0             # m — hard ceiling above terrain (realistic airspace limit)
    n_ground_stations: int = 5
    margin: float = 1000.0
    # Ground-station network: X layout (4 corners + centre) for n = 5.
    # gs_spacing = nearest-neighbour (corner-centre) distance.  2 km = GS detection range at
    # L_W 111 dB, SNR_eff >= 10 dB, wind <= 5 m/s (closed-form detection-range estimate),
    # so every point of the station square is within gs_spacing of >= 2 stations.
    # The simulation area is derived from it: scenario_half_size(cfg).
    gs_spacing: float = 2000.0          # m
    sep_min: float = 1000.0             # m — follower start distance from source start (min)
    sep_max: float = 3000.0             # m — follower start distance from source start (max)
    # Source (target) motion: cruise 140-150 km/h (Zaritskyi & Ponomarenko 2025, [6]) and a
    # coordinated-turn path with bounded bank (trajectory.build_turn_limited_path).
    source_speed_min: float = 39.0      # m/s
    source_speed_max: float = 42.0      # m/s
    source_speed_var: float = 0.05      # ± fraction, slow sinusoidal variation
    source_max_bank_deg: float = 30.0   # deg -> lateral accel <= g·tan(30°) = 5.7 m/s²
    # Source base altitude AGL (drawn once; ±20 % slow variation, source_altitude_factory).
    # [6]: ~200 m in the target area (this scenario), 700-2000 m on the route.
    source_agl_min: float = 150.0       # m
    source_agl_max: float = 250.0       # m
    # Atmospheric model parameters
    humidity_sea_level: float = 60.0    # % RH at sea level
    wind_speed_ref: float = 5.0         # m/s at reference height
    wind_dir_deg: float = 270.0         # meteorological (270 = from west)
    wind_power_exp: float = 0.14        # power-law exponent (open terrain)
    turbulence_Cn2: float = 1e-14       # refractive-index structure constant
    shadow_loss_db: float = 15.0        # dB beyond the ray-theory shadow distance (10-20 dB, Embleton 1996)
    # Noise & sensor model
    processing_latency: float = 0.15    # seconds — TDOA computation time
    n_rotors: int = 4
    base_self_noise_spl: float = 75.0   # dB at hover (single rotor)
    hover_tip_speed: float = 45.0       # m/s — lower for quadplane (wings offload rotors)
    base_ambient_spl: float = 35.0      # dB in calm conditions
    noise_cancellation_db: float = 15.0 # dB — ANC on ROTOR noise only
    wing_aero_ref_spl: float = 62.0     # dB wing trailing-edge noise at 20 m/s (not ANC-cancellable)
    wing_aero_ref_speed: float = 20.0   # m/s reference speed for wing noise calibration
    windscreen_reduction_db: float = 6.0 # dB flow-noise reduction from mic windscreens (6=foam, 10=recessed flush)
    gs_windscreen_db: float = 15.0      # dB wind-noise reduction for ground station mics (15=outdoor foam ball screen)
    source_strength: float = 2.0        # monopole source strength (m³/s); used only when engine_signature.source_lw_db is None (L_W ≈ 155–161 dB)
    # Terrain multipath (Delany-Bazley ground model)
    sigma_e: float = 200_000.0          # Pa·s/m² — agricultural field (100k=grass, 300k=soil)
    # Beamformer mode (Zaritskyi et al. 2025)
    beamformer_mode: str = "bartlett"   # "bartlett" | "capon"
    # Onboard snapshot model; the only supported value is "lines": per received engine line,
    # N = τ_int·Δf snapshots at the per-line SNR with coloured noise
    # (sensing.simulated_sensor.estimate_doa_lines).
    doa_snapshot_model: str = "lines"
    doa_tau_int: float = 0.2            # s, integration time per bearing (one step)
    doa_bin_hz: float = 5.0             # Hz, analysis bin (1/0.2 s); N = round(τ_int·Δf) = 1
    rotor_coherent_fraction: float = 1.0  # coherent part of the rotor residue after ANC (assumption)
    # Airborne array hardware ("lines" path only)
    mic_centre_height: float = 0.2      # m, centre mic above the 4 outer mics (pyramid; 0 = planar array)
    mic_self_noise_db: float = 25.0     # dB(A), MEMS self-noise (IM69D130: SNR 69 dB(A) re 94 dB)
    mic_aop_db: float = 130.0           # dB SPL, acoustic overload point (IM69D130), checked before ANC
    attitude_error_deg: float = 1.0     # deg, AHRS attitude/heading error, added to the bearing σ (RSS)
    # Onboard bearing gate ("lines" path): 10·lg(N·Σ s_n) of the per-line SNR. 12 dB = outliers
    # (> 10°) ≤ 3 % and RMSE ≈ 1.1-1.2 × CRB (Monte Carlo of estimate_doa_lines)
    onboard_snr_gate_db: float = 12.0
    # Quadplane cruise with the lift rotors parked: no rotor noise at the array (broadband SNR,
    # spectral model, level before ANC). The pusher propeller / engine is not modelled.
    lift_rotors_stopped: bool = False
    # Engine spectral signature — default to the Class-2 piston-engine UAV (IJC 2025)
    engine_signature: EngineSignature = field(default_factory=PistonEngineSignature)
    # Bearing-only EKF tracker
    use_ekf: bool = True                          # enable EKF for 3-D target state estimation
    ekf_sigma_accel: float = 10.0                 # m/s² — target manoeuvre noise std (= the GS tracker value for the turn-limited target, lateral ≤ 5.7 m/s²)
    ekf_r_prior: float = 8000.0                    # m — initial range prior; overridden at init time by GS estimate
    ekf_convergence_threshold: float = 150.0      # m — position std; hard convergence threshold
    ekf_min_bearing_change_deg: float = 5.0       # deg — min total bearing change for observability
    ekf_observability_window: int = 10            # steps — window for bearing-rate check
    ekf_reseed_gap_s: float = 3.0                 # s — no accepted onboard update for this long → reset; next bearing re-seeds from the GS track
    # EKF-weighted follow phase blend (soft convergence — no hard switching)
    ekf_blend_exponent: float = 2.0               # quadratic ramp; 1=linear, 2=quadratic
    # Proportional Navigation guidance (active when EKF blend weight > 0)
    use_proportional_nav: bool = True             # replace pure pursuit with PN when EKF has range
    pn_gain: float = 3.0                          # PN constant N (3=pure PN, 4–5=augmented PN)
    # Observability / stagnation manoeuvre
    enable_obs_manoeuvre: bool = True             # enable zig-zag + altitude probe when EKF stalls
    obs_stagnant_steps: int = 30                  # steps of non-growing intensity before trigger
    obs_intensity_margin: float = 1.02            # growth < 2% counts as stagnant
    obs_wait_s: float = 20.0                      # min seconds between manoeuvre triggers
    obs_probe_steps: int = 10                     # steps per half-cycle of vertical fast-dither (2 s)
    obs_az_offset_deg: float = 15.0               # sustained horizontal bearing offset for EKF observability (degrees)
    obs_alt_boost_m: float = 75.0                 # altitude excursion during manoeuvre (m)
    obs_snr_gate_db: float = 15.0                 # dB — suppress HORIZONTAL manoeuvres when SNR is above this
    obs_alt_snr_gate_db: float = 25.0           # dB — suppress ALTITUDE probes when SNR is above this; must be > obs_snr_gate_db so altitude corrections still fire at close range
    ekf_alt_lead_m: float = 30.0                 # m — upward lead added to EKF altitude target (approaches source from above)
    # Plateau escape manoeuvre (independent from brutal override)
    obs_plateau_window_s: float = 60.0           # s  — window of no intensity/SNR growth that triggers the escape
    obs_plateau_growth_db: float = 1.0           # dB — minimum dB gain over the window to count as "growing"
    obs_plateau_boost_m: float = 500.0           # m  — altitude excursion magnitude for blind ±500 m boost
    obs_plateau_hold_s: float = 50.0             # s  — how long to hold the altitude target (covers 500m @ 12 m/s climb)
    # Regression recovery: return to peak-SNR altitude when signal degrades
    obs_regression_threshold: float = 0.25       # linear fraction drop from peak SNR that triggers return to peak altitude (0.25 = 25%  ≈ −1.25 dB)
    obs_regression_hold_s: float = 30.0          # s — hold duration and cooldown for regression (shorter than plateau: targeted return, not exploration)
    # Early-exit from any active altitude manoeuvre
    obs_alt_early_exit_min_s: float = 10.0       # s — minimum hold before early exit is considered
    obs_alt_exit_fall_s: float = 10.0            # s — comparison window: current signal vs value this many seconds ago
    obs_alt_exit_confirm_steps: int = 3          # consecutive steps the fall condition must hold before exit fires (debounce)
    # DOA elevation integral controller
    el_integral_decay: float = 0.95              # per-step EMA decay (τ ≈ 4 s at dt=0.2 s)
    el_integral_max_boost_m: float = 150.0       # m — clamp on altitude correction from elevation integral
    # Live weather (OpenWeatherMap).  Set owm_api_key to enable.
    owm_api_key: str = os.getenv("OWM_API_KEY", "")               # OWM API key; empty = use fixed config values
    owm_lat: float = 50.50             # latitude of the simulated area
    owm_lon: float = 19.50             # longitude of the simulated area
    weather_refresh_sim_s: float = 60.0 # sim-seconds between weather refreshes
    # Flight dynamics -- quadplane (multirotor + fixed wing)
    max_bank_deg: float = 55.0          # degrees -- rotor-assisted bank
    max_climb_rate: float = 12.0        # m/s -- direct rotor thrust
    max_descent_rate: float = 10.0      # m/s
    max_forward_accel: float = 6.0      # m/s^2


# ── Result container ───────────────────────────────────────────

@dataclass
class SimResult:
    """Collected time-series from a follow run."""
    times: np.ndarray = field(default_factory=lambda: np.empty(0))
    src_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    uav_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    dist_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    int_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    los_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    agl_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    src_agl_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    src_speed_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    uav_speed_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    gs_triang_error_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Horizontal (2-D) follower-to-source distances (m). dist_log is the true 3-D distance.
    # dist_2d_log: truth, ‖src_xy − follower_xy‖ (evaluation; compare with est_dist_2d_log).
    # est_dist_2d_log: estimate from the GS triangulated fix (the fix has no altitude);
    #   NaN when the fix failed (< 2 stations). dist² ≈ dist_2d² + Δz².
    dist_2d_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    est_dist_2d_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Ground-station tracker (fusion/gs_tracking.py): 2-D EKF over all GS bearings, log only
    # (guidance does not read it). Position predicted to each step; NaN before the track starts.
    gs_track_pos_log: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    gs_track_cov_log: np.ndarray = field(default_factory=lambda: np.empty((0, 2, 2)))
    gs_track_err_log: np.ndarray = field(default_factory=lambda: np.empty(0))   # truth metric (m)
    gs_track_nees_log: np.ndarray = field(default_factory=lambda: np.empty(0))  # 2-D position NEES
    gs_intensity_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    # New realism logs
    snr_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Per-line SNR at the follower array (sensing/noise_spectrum.py): engine lines vs.
    # the noise PSD in one 1/dt bin. Log only (snr_log, the broadband ratio, still drives the loop).
    snr_line_log: np.ndarray = field(default_factory=lambda: np.empty(0))       # combined, dB
    snr_line_best_log: np.ndarray = field(default_factory=lambda: np.empty(0))  # best line, dB
    doa_sigma_log: np.ndarray = field(default_factory=lambda: np.empty(0))      # onboard σ_az (rad), CRB
    # Elevation σ from the same CRB (rad; 45° cap at the horizon: planar array, log only,
    # the EKF still uses σ_az for both), and the array gain (dB) at the best line toward the
    # true direction: Bartlett M²/aᴴΓa and MVDR aᴴΓ⁻¹a (10·lg 5 = 7.0 dB in white noise).
    doa_sigma_el_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    array_gain_bartlett_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    array_gain_mvdr_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Level at a microphone before ANC (dB SPL) and overload (>= cfg.mic_aop_db)
    array_spl_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    mic_overload_log: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    doppler_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    self_noise_spl_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Beamformer DOA logs
    doa_az_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    doa_el_log: np.ndarray = field(default_factory=lambda: np.empty(0))
    doa_error_log: np.ndarray = field(default_factory=lambda: np.empty(0))  # angular error (rad)
    # EKF tracker logs
    ekf_pos_log: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))   # (N, 3) estimated target pos
    ekf_vel_log: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))   # (N, 3) estimated target vel
    ekf_std_log: np.ndarray = field(default_factory=lambda: np.empty(0))        # (N,) position std (m)
    ekf_err_log: np.ndarray = field(default_factory=lambda: np.empty(0))        # (N,) ||ekf_pos - true_src|| (m)
    reached: bool = False
    end_reason: str = ""          # "geometric" | "acoustic_db" | "acoustic_snr" | ""
    # Scalars carried for visualisation / summary
    source_speed: float = 0.0
    uav_speed: float = 0.0
    source_altitude_agl: float = 0.0
    uav_altitude_agl: float = 0.0
    waypoints: np.ndarray = field(default_factory=lambda: np.empty(0))
    ground_stations: np.ndarray = field(default_factory=lambda: np.empty(0))
    rng_seed: int = 0


# ── Setup helpers ──────────────────────────────────────────────

_LEGACY_RENDEZVOUS_DB = 110.0   # dB, rendezvous level for a monopole source_strength source (no L_W)
GS_HEIGHT_AGL = 5.0             # m, ground-station array height above terrain (placement and wind)
EKF_VZ_PRIOR = 5.0              # m/s, vertical-velocity std of the onboard EKF start (terrain following)


def rendezvous_level_db(cfg: SimConfig) -> float:
    """Acoustic rendezvous level (dB re 1e-12 W/m²).

    ``cfg.rendezvous_db`` when set; else the free-field level of a source with
    ``engine_signature.source_lw_db`` at ``rendezvous_radius``:
    L_W − 10·lg(4π r²) (111 dB at 100 m → 60.0 dB); else 110 dB.
    """
    if cfg.rendezvous_db is not None:
        return float(cfg.rendezvous_db)
    lw = getattr(cfg.engine_signature, "source_lw_db", None)
    if lw is None:
        return _LEGACY_RENDEZVOUS_DB
    return float(lw - 10.0 * np.log10(4.0 * np.pi * cfg.rendezvous_radius ** 2))


def path_with_history(source_func, dt):
    """Source path for any t: ``source_func`` for t >= 0, straight back-extrapolation before.

    ``source_func`` clamps t < 0 to the start point; the emission time of the first steps
    is negative (≈ r/c, up to ~6 s at the stations), so a clamped path would park the source.
    Before t = 0 the source flies at its start velocity (forward difference over ``dt``).
    """
    p0 = source_func(0.0)
    v0 = (source_func(dt) - p0) / dt

    def src_at(t):
        return source_func(t) if t >= 0.0 else p0 + v0 * t
    return src_at


def emission_state(src_at, t, rcv_pos, atmo, dt):
    """(t_e, position, velocity) of the source at the emission time of the sound at ``rcv_pos``.

    Receivers hear the source where it was at t_e = t − r/c, not where it
    is at t. c = c(T) of ``atmo`` at the mid height of the path (nominal ``SOUND_SPEED``
    without atmosphere). Velocity: backward difference over ``dt``, like ``source_vel``.
    """
    rcv = np.asarray(rcv_pos, dtype=float)
    if atmo is not None:
        c = float(atmo.sound_speed(0.5 * (src_at(t)[2] + rcv[2])))
    else:
        c = SOUND_SPEED
    t_e = emission_time(src_at, t, rcv, c)
    p = src_at(t_e)
    return t_e, p, (p - src_at(t_e - dt)) / dt


def scenario_half_size(cfg: SimConfig) -> float:
    """Half side (m) of the square simulation area for ``load_terrain(half_size_m=...)``.

    The inner box (area minus ``margin``) holds waypoints, follower start and stations.
    Its half side is gs_spacing / sqrt(2), so the X layout of ``_place_ground_stations``
    (corners of the inner box + centre) has corner-centre distance = gs_spacing.
    """
    return cfg.gs_spacing / np.sqrt(2.0) + cfg.margin


def _place_ground_stations(terrain, rng, n, margin):
    """Place *n* ground stations with roughly equal mutual spacing.

    Strategy: arrange candidate positions on a regular pattern, then apply
    ±20 % random displacement to each coordinate to simulate real-world
    placement error.  The stations are snapped to terrain + 5 m AGL.

    For n≤5 we use a deterministic pattern that maximises minimum pair
    distance inside the rectangular area:
      1 — centre
      2 — two opposite corners
      3 — equilateral triangle centred in area
      4 — square grid
      5 — square grid + centre
    For n>5 we fall back to a Poisson-disk-like greedy sampling.
    """
    xlo, xhi = terrain.x_min + margin, terrain.x_max - margin
    ylo, yhi = terrain.y_min + margin, terrain.y_max - margin
    cx, cy = 0.5 * (xlo + xhi), 0.5 * (ylo + yhi)
    rx, ry = 0.5 * (xhi - xlo), 0.5 * (yhi - ylo)

    if n == 1:
        ideal = np.array([[cx, cy]])
    elif n == 2:
        ideal = np.array([[xlo, ylo], [xhi, yhi]])
    elif n == 3:
        r = min(rx, ry) * 0.8
        ideal = np.array([
            [cx + r * np.cos(a), cy + r * np.sin(a)]
            for a in np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 3, endpoint=False)
        ])
    elif n == 4:
        ideal = np.array([[xlo, ylo], [xhi, ylo], [xhi, yhi], [xlo, yhi]])
    elif n == 5:
        ideal = np.array([
            [xlo, ylo], [xhi, ylo], [xhi, yhi], [xlo, yhi],
            [cx, cy],
        ])
    else:
        # greedy farthest-point sampling
        pts = [np.array([cx, cy])]
        for _ in range(n - 1):
            best, best_d = None, -1
            for _trial in range(200):
                cand = np.array([rng.uniform(xlo, xhi), rng.uniform(ylo, yhi)])
                d = min(np.linalg.norm(cand - p) for p in pts)
                if d > best_d:
                    best, best_d = cand, d
            pts.append(best)
        ideal = np.array(pts)

    # Apply ±20 % jitter relative to the ideal inter-station spacing
    if n > 1:
        dists = [np.linalg.norm(ideal[i] - ideal[j])
                 for i in range(n) for j in range(i + 1, n)]
        spacing = np.mean(dists)
        jitter_amp = 0.20 * spacing
        ideal += rng.uniform(-jitter_amp, jitter_amp, size=ideal.shape)

    # Clamp inside usable area
    ideal[:, 0] = np.clip(ideal[:, 0], xlo, xhi)
    ideal[:, 1] = np.clip(ideal[:, 1], ylo, yhi)

    stations = np.array([
        terrain.snap_to_surface(np.array([x, y, 0.0]), GS_HEIGHT_AGL)
        for x, y in ideal
    ])
    return stations


def setup_scenario(terrain: TerrainModel, cfg: SimConfig, rng_seed=None):
    """Generate random scenario: speeds, altitudes, waypoints, follower start, stations."""
    if rng_seed is None:
        rng_seed = np.random.SeedSequence().entropy
    rng = np.random.default_rng(rng_seed)
    print(f"RNG seed: {rng_seed}")
    print(f"RNG: {rng}")

    source_speed = float(rng.uniform(cfg.source_speed_min, cfg.source_speed_max))
    uav_speed = float(rng.uniform(80.0, 120.0))
    source_agl = float(rng.uniform(cfg.source_agl_min, cfg.source_agl_max))
    # Clamp follower AGL to the hard ceiling so initial position never violates max_agl
    uav_agl = float(np.clip(rng.uniform(30.0, 3000.0), 30.0, cfg.max_agl))

    # Resonance-centre draw (generic EngineSignature; unused by PistonEngineSignature's
    # shaft-order lines, kept so the shared-rng sequence and scenario geometry per seed stay)
    cfg.engine_signature.randomise_resonance(rng)
    print(f"Engine signature: f₀ range {cfg.engine_signature.f0_min:.0f}–"
          f"{cfg.engine_signature.f0_max:.0f} Hz, "
          f"{len(cfg.engine_signature.spectral_lines(source_speed))} lines")

    speed_func = source_speed_factory(rng, source_speed, cfg.source_speed_var)
    follower_speed_func = follower_speed_factory(rng, uav_speed)
    agl_func = source_altitude_factory(rng, source_agl)

    # Waypoints
    n_wp = int(rng.integers(4, 8))
    m = cfg.margin
    waypoints = np.zeros((n_wp, 3))
    for i in range(n_wp):
        wx = float(rng.uniform(terrain.x_min + m, terrain.x_max - m))
        wy = float(rng.uniform(terrain.y_min + m, terrain.y_max - m))
        wz = terrain.terrain_z(wx, wy) + source_agl
        waypoints[i] = [wx, wy, wz]

    # Follower start (sep_min–sep_max from source start)
    src_xy = waypoints[0, :2]
    for _ in range(10_000):
        cx = float(rng.uniform(terrain.x_min + m, terrain.x_max - m))
        cy = float(rng.uniform(terrain.y_min + m, terrain.y_max - m))
        sep = np.linalg.norm(np.array([cx, cy]) - src_xy)
        if cfg.sep_min <= sep <= cfg.sep_max:
            break
    else:
        raise ValueError(f"no follower start {cfg.sep_min:.0f}-{cfg.sep_max:.0f} m from the "
                         "source start inside the area; widen sep_min/sep_max or the area")
    uav_start = np.array([cx, cy, terrain.terrain_z(cx, cy) + uav_agl])

    # Ground stations — equidistant grid with ±20% placement jitter
    gs = _place_ground_stations(terrain, rng, cfg.n_ground_stations, m)

    # Atmospheric profile centred on the terrain
    ground_elev = float(terrain.elev.mean())
    atmo = AtmosphericProfile(
        ground_elevation=ground_elev,
        humidity_sea_level=cfg.humidity_sea_level,
        wind_speed_ref=cfg.wind_speed_ref,
        wind_dir_deg=cfg.wind_dir_deg,
        wind_ref_height=10.0,
        wind_power_exp=cfg.wind_power_exp,
        turbulence_Cn2=cfg.turbulence_Cn2,
        shadow_loss_db=cfg.shadow_loss_db,
    )

    # Flight envelope
    envelope = FlightEnvelope(
        max_bank_deg=cfg.max_bank_deg,
        max_climb_rate=cfg.max_climb_rate,
        max_descent_rate=cfg.max_descent_rate,
        max_forward_accel=cfg.max_forward_accel,
    )

    # Weather fetcher (live OWM data if key is set, else static defaults)
    weather = WeatherFetcher(
        api_key=cfg.owm_api_key,
        lat=cfg.owm_lat, lon=cfg.owm_lon,
        refresh_interval=cfg.weather_refresh_sim_s,
        verbose=True,
    )
    if cfg.owm_api_key:
        print(f"Weather: live OWM feed @ ({cfg.owm_lat:.2f}°N, "
              f"{cfg.owm_lon:.2f}°E), refresh every "
              f"{cfg.weather_refresh_sim_s:.0f}s")
        # Apply first fetch immediately so initial atmo reflects real weather
        weather.apply_to_profile(atmo)
    else:
        print(f"Atmosphere: RH={cfg.humidity_sea_level}%, "
              f"wind={cfg.wind_speed_ref} m/s @ {cfg.wind_dir_deg}°, "
              f"C²_n={cfg.turbulence_Cn2:.0e}")

    print(f"Flight envelope (quadplane): bank={cfg.max_bank_deg}°, "
          f"turn_floor=30°/s, "
          f"climb={cfg.max_climb_rate} m/s, descent={cfg.max_descent_rate} m/s")
    print(f"Processing latency: {cfg.processing_latency*1000:.0f} ms, "
          f"ANC: {cfg.noise_cancellation_db:.0f} dB")
    print(f"Initial separation: {sep:.0f} m")

    return dict(
        rng=rng, rng_seed=rng_seed,
        source_speed=source_speed, uav_speed=uav_speed,
        source_agl=source_agl, uav_agl=uav_agl,
        speed_func=speed_func, follower_speed_func=follower_speed_func,
        agl_func=agl_func,
        waypoints=waypoints, uav_start=uav_start,
        ground_stations=gs, sep=sep,
        # Pass actual separation so EKF range prior is realistic
        initial_sep=sep,
        atmo=atmo, envelope=envelope,
        weather=weather,
    )


# ── Main simulation loop ────────────────────────────────────────────

def run_scenario(
    terrain: TerrainModel,
    cfg: SimConfig,
    scenario: dict,
    publisher: "MetricsPublisher | None" = None,
) -> SimResult:
    """Execute the UAV-vs-UAV follow run and return collected results.

    Parameters
    ----------
    publisher:
        Optional :class:`~terrain_uav_poc.metrics_publisher.MetricsPublisher`
        instance.  When provided, every time-step is streamed to InfluxDB for
        real-time Grafana dashboards.  Pass ``None`` (default) for the
        original batch-only behaviour.
    """
    rng = scenario["rng"]
    # Source power (W) for every intensity call, from the engine model's L_W
    # (e.g. PistonEngineSignature: 2-stroke ICE); None = monopole source_strength
    src_lw_db = getattr(cfg.engine_signature, "source_lw_db", None)
    src_power_w = None if src_lw_db is None else lw_to_power(src_lw_db)
    rdv_db = rendezvous_level_db(cfg)
    uav_speed_base = scenario["uav_speed"]
    uav_agl = scenario["uav_agl"]
    gs = scenario["ground_stations"]
    speed_func = scenario["speed_func"]
    follower_speed_func = scenario["follower_speed_func"]
    atmo = scenario["atmo"]
    envelope = scenario["envelope"]
    weather = scenario["weather"]

    # Track when we last applied a weather update (sim time)
    _last_weather_refresh = -cfg.weather_refresh_sim_s

    source_func, total_time = build_turn_limited_path(
        terrain, scenario["waypoints"], speed_func, scenario["agl_func"],
        t_max=cfg.max_time + 1.0, max_bank_deg=cfg.source_max_bank_deg,
    )
    sim_time = min(total_time, cfg.max_time)
    src_at = path_with_history(source_func, cfg.dt)   # emission times before t = 0
    print(f"Source trajectory: {total_time:.1f}s, capped at {sim_time:.1f}s")
    print("\nRunning UAV-vs-UAV follow...")

    uav_pos = scenario["uav_start"].copy()
    times, src_l, uav_l, dist_l, int_l, los_l = [], [], [], [], [], []
    agl_l, src_agl_l, spd_l, uav_spd_l = [], [], [], []
    gs_err_l, gs_int_l = [], []
    snr_l, doppler_l, self_noise_l = [], [], []
    doa_az_l, doa_el_l, doa_err_l = [], [], []
    ekf_pos_l, ekf_vel_l, ekf_std_l, ekf_err_l = [], [], [], []

    t, step, reached, end_reason = 0.0, 0, False, ""
    triang_err, gs_int = 0.0, [0.0] * len(gs)
    dist_2d_l, est_dist_2d_l = [], []
    # GS tracker with the sound travel time: c(T) at the station height (stations measure
    # their air temperature), the mid height of the target band as the assumed source height and
    # the target-class lateral acceleration at the bank limit for the manoeuvre over τ
    gs_z = float(np.mean([g[2] for g in gs]))
    gs_tracker = GroundStationTracker(
        sound_speed=float(atmo.sound_speed(gs_z)),
        source_height_m=0.5 * (cfg.source_agl_min + cfg.source_agl_max) - GS_HEIGHT_AGL,
        retard_accel=9.81 * math.tan(math.radians(cfg.source_max_bank_deg)))
    noise_model = NoiseSpectrumModel(
        n_rotors=cfg.n_rotors, base_self_noise_spl=cfg.base_self_noise_spl,
        hover_tip_speed=cfg.hover_tip_speed, noise_cancellation_db=cfg.noise_cancellation_db,
        wing_aero_ref_spl=cfg.wing_aero_ref_spl, wing_aero_ref_speed=cfg.wing_aero_ref_speed,
        windscreen_reduction_db=cfg.windscreen_reduction_db, base_ambient_spl=cfg.base_ambient_spl,
        rotor_coherent_fraction=cfg.rotor_coherent_fraction,
        mic_self_noise_db=cfg.mic_self_noise_db, lift_rotors_stopped=cfg.lift_rotors_stopped)
    onboard_offsets = array_offsets(MIC_ARM, cfg.mic_centre_height)   # "lines" path, CRB, gains
    att_err = np.radians(cfg.attitude_error_deg)
    sig_cap = np.radians(45.0)
    if cfg.doa_snapshot_model != "lines":
        raise ValueError(f"doa_snapshot_model must be 'lines', got {cfg.doa_snapshot_model!r}")
    if cfg.beamformer_mode not in ("bartlett", "capon"):
        raise ValueError(f"beamformer_mode must be 'bartlett' or 'capon', got {cfg.beamformer_mode!r}")
    n_snap = n_snapshots(cfg.doa_tau_int, cfg.doa_bin_hz)
    snr_line_l, snr_line_best_l, doa_sigma_l = [], [], []
    doa_sigma_el_l, ag_bart_l, ag_mvdr_l = [], [], []
    array_spl_l, mic_overload_l = [], []
    gst_pos_l, gst_cov_l, gst_err_l, gst_nees_l = [], [], [], []
    prev_direction = np.zeros(3)
    prev_src = None
    prev_uav = uav_pos.copy()

    # Processing latency: DOA buffer (ring buffer of past directions)
    latency_steps = max(1, math.ceil(cfg.processing_latency / cfg.dt))
    doa_buffer = []

    # Ground-station fix used for the search direction (area centre until the first valid fix)
    gs_est_xy = np.array([0.0, 0.0])
    gs_fix_valid = False

    # Bearing-only EKF tracker. Range prior: the horizontal range to the GS fix when one
    # exists, else cfg.ekf_r_prior (no ground truth).
    _ekf_r_prior = float(cfg.ekf_r_prior)
    _ekf_n_acc, _ekf_last_accept_t = 0, 0.0             # re-seed rule
    tracker = BearingOnlyEKF(
        sigma_accel=cfg.ekf_sigma_accel,
        dt=cfg.dt,
        convergence_threshold=cfg.ekf_convergence_threshold,
        min_bearing_change_deg=cfg.ekf_min_bearing_change_deg,
        observability_window=cfg.ekf_observability_window,
        # Retarded-time bearing model (as the GS tracker): c(T) at the mid of
        # the target band, manoeuvre over τ with the source bank limit (g·tan 30° = 5.7 m/s²)
        sound_speed=float(atmo.sound_speed(atmo.ground_elev
                                           + 0.5 * (cfg.source_agl_min + cfg.source_agl_max))),
        retard_accel=9.81 * math.tan(math.radians(cfg.source_max_bank_deg)),
    )

    # Proportional Navigation: previous LOS unit vector (world frame)
    prev_los = np.zeros(3)

    # Altitude controller (two-tier: large manoeuvre + small tuning)
    alt_state = AltitudeState(peak_snr_z=float(scenario["uav_start"][2]))
    # Sustained horizontal offset state
    last_obs_manoeuvre_t: float = -cfg.obs_wait_s
    # Sustained horizontal offset state (OffsetState: sign +1.0, flip_t -1.0; flip_t is never reset)
    offset_state = OffsetState()

    # Wind speed at follower altitude for ambient noise
    wind_at_follower = atmo.wind_speed(max(uav_agl, 10.0))

    sig = cfg.engine_signature

    while t <= sim_time:
        _ekf_was_init = tracker.is_initialised
        src = source_func(t)
        dist = np.linalg.norm(src - uav_pos)

        # ── Live weather refresh (every weather_refresh_sim_s) ──
        if t - _last_weather_refresh >= cfg.weather_refresh_sim_s:
            weather.apply_to_profile(atmo)
            _last_weather_refresh = t

        # ── Velocity estimation (finite differences) ──
        if prev_src is not None:
            source_vel = (src - prev_src) / cfg.dt
            follower_vel = (uav_pos - prev_uav) / cfg.dt
        else:
            # First step: source velocity = forward difference of the simulated path; follower:
            # its speed toward the area centre at its own height (the search direction before
            # any GS fix), so wing/flow noise, rpm and Doppler are not those of a standstill.
            source_vel = (source_func(t + cfg.dt) - src) / cfg.dt
            to_centre = np.array([-uav_pos[0], -uav_pos[1], 0.0])
            follower_vel = (follower_speed_func(t) * to_centre / max(np.linalg.norm(to_centre), 1e-9)
                            if np.linalg.norm(to_centre) > 1e-9 else np.zeros(3))

        # Sound travel time: the onboard array hears the source at its
        # emission-time state (src_e, vel_e); truth for evaluation and guidance stays src
        _, src_e, vel_e = emission_state(src_at, t, uav_pos, atmo, cfg.dt)

        # Engine spectral lines for the source speed at emission (emitted frame)
        src_spd = float(np.linalg.norm(vel_e))
        s_lines = sig.spectral_lines(src_spd)

        # ── Intensity with Doppler, convective amplification, terrain terms ──
        inten, rx_lines = terrain_intensity(
            terrain, src_e, uav_pos, atmo=atmo, rng=rng,
            source_vel=vel_e, obs_vel=follower_vel,
            source_strength=cfg.source_strength,
            spectral_lines=s_lines,
            sigma_e=cfg.sigma_e,
            source_power_w=src_power_w,
            return_lines=True,
        )
        is_los, _ = check_los(terrain, src, uav_pos)
        if len(los_l) > 0 and los_l[-1] != is_los:
            if publisher:
                publisher.publish_event(t, "los_transition", "LOS Acquired" if is_los else "LOS Lost")
        agl = uav_pos[2] - terrain.terrain_z(uav_pos[0], uav_pos[1])
        src_agl = src[2] - terrain.terrain_z(src[0], src[1])

        # ── Doppler ratio for logging ──
        doppler_r = doppler_shift_ratio(vel_e, follower_vel, src_e, uav_pos)

        # ── SNR: signal vs rotor noise (ANC) + wing aero noise + flow noise + ambient ──
        # ANC with rotor reference mics cancels ROTOR noise only.
        # Wing aerodynamic and flow noise are NOT cancellable.
        follower_airspeed = np.linalg.norm(follower_vel)
        self_spl = rotor_self_noise_spl(follower_airspeed, cfg.n_rotors,
                                        cfg.base_self_noise_spl,
                                        cfg.hover_tip_speed)
        self_spl_effective = max(self_spl - cfg.noise_cancellation_db, 0.0)
        self_i = spl_to_intensity(self_spl_effective)
        rotor_raw_i = spl_to_intensity(self_spl)          # before ANC (array level)
        if cfg.lift_rotors_stopped:                       # lift rotors parked: no rotor noise
            self_spl = self_spl_effective = 0.0
            self_i = rotor_raw_i = 0.0
        wing_i = wing_aero_noise_intensity(follower_airspeed,
                                           cfg.wing_aero_ref_spl,
                                           cfg.wing_aero_ref_speed)
        flow_i = flow_noise_intensity(follower_airspeed, cfg.windscreen_reduction_db)
        wind_at_follower = atmo.wind_speed(max(agl, 10.0))
        ambient_i = ambient_noise_intensity(wind_at_follower, cfg.base_ambient_spl)
        snr_db = compute_snr_db(inten, self_i, ambient_i, wing_i, flow_i)
        # Per-line SNR against the spectral noise model
        psd_fn = lambda f, _v=follower_airspeed, _w=wind_at_follower: noise_model.psd(f, _v, _w)["total"]  # noqa: E731
        snr_line = line_snr_db(rx_lines, psd_fn, cfg.doa_bin_hz)
        # Onboard bearing std: stochastic CRB from the per-line SNR, N = τ_int·Δf
        # snapshots and the noise coherence per line, at the true direction (simulation).
        cov_fn = (lambda f, _v=follower_airspeed, _w=wind_at_follower:  # noqa: E731
                  noise_model.covariance(f, _v, _w, onboard_offsets, cfg.doa_bin_hz))
        d_true = src_e - uav_pos          # arrival direction (emission-time position)
        az_true = float(np.arctan2(d_true[1], d_true[0]))
        el_true = float(np.arctan2(d_true[2], np.linalg.norm(d_true[:2])))
        covs = [cov_fn(f) for f in snr_line["f"]]
        gammas = [q / (np.real(np.trace(q)) / len(onboard_offsets)) for q in covs]   # Γ, mean diagonal 1
        sigma_onboard, sigma_el_onboard = doa_crb(snr_line["snr_lin"], snr_line["f"], gammas,
                                                  onboard_offsets, az_true, el_true, n_snap=n_snap)
        # Per-line gate: below it the bearing is outlier-dominated, the CRB does not hold
        line_ok = (snr_line["combined"] + 10 * np.log10(n_snap)) >= cfg.onboard_snr_gate_db
        if not line_ok:
            sigma_onboard = sigma_el_onboard = sig_cap
        # Attitude error rotates the array-frame bearing into the world frame: add in quadrature
        sigma_onboard = float(min(np.hypot(sigma_onboard, att_err), sig_cap))
        sigma_el_onboard = float(min(np.hypot(sigma_el_onboard, att_err), sig_cap))
        if len(snr_line["f"]):
            kb = int(np.argmax(snr_line["snr_lin"]))
            ag_b, ag_m = array_gains_db(gammas[kb], onboard_offsets, snr_line["f"][kb], az_true, el_true)
        else:
            ag_b = ag_m = float("nan")
        # Level at a microphone before ANC (ANC is digital, after the ADC): overload check
        mic_i = spl_to_intensity(cfg.mic_self_noise_db)
        array_spl = 10 * np.log10((inten + rotor_raw_i + wing_i + flow_i
                                   + ambient_i + mic_i) / 1e-12)

        times.append(t)
        src_l.append(src.copy())
        uav_l.append(uav_pos.copy())
        dist_l.append(dist)
        int_l.append(inten)
        los_l.append(is_los)
        agl_l.append(agl)
        src_agl_l.append(src_agl)
        spd_l.append(speed_func(t))
        uav_spd_l.append(follower_speed_func(t))
        snr_l.append(snr_db)
        snr_line_l.append(snr_line["combined"])
        snr_line_best_l.append(snr_line["best"])
        doa_sigma_l.append(sigma_onboard)
        doa_sigma_el_l.append(sigma_el_onboard)
        array_spl_l.append(array_spl)
        mic_overload_l.append(bool(array_spl >= cfg.mic_aop_db))
        ag_bart_l.append(ag_b)
        ag_mvdr_l.append(ag_m)
        doppler_l.append(doppler_r)
        self_noise_l.append(self_spl_effective)

        if step % 5 == 0:
            # Stations hear the wind at their own height; a failed fix (NaN, < 2 stations) keeps
            # the last valid fix. Each station hears the source at its own emission time; the fix error is
            # against the current position (the lag is part of the error)
            gs_emit = []
            for g in gs:
                _, p_e, v_e = emission_state(src_at, t, g, atmo, cfg.dt)
                gs_emit.append((p_e, v_e, sig.spectral_lines(float(np.linalg.norm(v_e)))))
            gs_fix_xy, triang_err, gs_obs = triangulate_from_stations(
                terrain, rng, src, gs, atmo=atmo, emission=gs_emit,
                source_vel=source_vel, wind_speed=atmo.wind_speed(GS_HEIGHT_AGL),
                source_strength=cfg.source_strength,
                spectral_lines=s_lines,
                gs_windscreen_db=cfg.gs_windscreen_db,
                source_power_w=src_power_w,
                return_obs=True,
            )
            if np.all(np.isfinite(gs_fix_xy)):
                gs_est_xy, gs_fix_valid = gs_fix_xy, True
            gs_tracker.update(t, [StationBearing(xy, az, sg) for xy, az, sg in gs_obs])
            gs_int = [
                terrain_intensity(terrain, p_e, g, atmo=atmo, rng=rng,
                                  source_vel=v_e,
                                  source_strength=cfg.source_strength,
                                  spectral_lines=l_e,
                                  sigma_e=cfg.sigma_e,
                                  source_power_w=src_power_w)
                for g, (p_e, v_e, l_e) in zip(gs, gs_emit)
            ]
        gs_err_l.append(triang_err)
        gs_int_l.append(gs_int)
        # Horizontal distances: truth (evaluation) and estimate from the latest GS fix (the fix
        # has no altitude). A failed fix (err inf): NaN.
        dist_2d = float(np.linalg.norm(src[:2] - uav_pos[:2]))
        est_dist_2d = (float(np.linalg.norm(gs_est_xy - uav_pos[:2]))
                       if np.isfinite(triang_err) else float("nan"))
        dist_2d_l.append(dist_2d)
        est_dist_2d_l.append(est_dist_2d)
        # Ground-station track (estimate) and its error against truth (evaluation only)
        gst_pos, gst_cov = gs_tracker.position_at(t)
        gst_pos_l.append(gst_pos)
        gst_cov_l.append(gst_cov)
        if gs_tracker.is_initialised:
            e_xy = gst_pos - src[:2]
            gst_err_l.append(float(np.linalg.norm(e_xy)))
            gst_nees_l.append(float(e_xy @ np.linalg.solve(gst_cov, e_xy)))
        else:
            gst_err_l.append(float("nan"))
            gst_nees_l.append(float("nan"))

        if step % 25 == 0:
            tag = "LOS" if is_los else "SHADOW"
            print(f"  t={t:.0f}s  dist={dist:.0f}m  dist_2d={dist_2d:.0f}m  est_dist_2d={est_dist_2d:.0f}m  "
                  f"AGL={agl:.0f}m  {tag}  "
                  f"I={10*np.log10(max(inten,1e-30)/1e-12):.0f}dB  "
                  f"SNR={snr_db:.0f}dB  SNR_line={snr_line['combined']:.0f}dB  Dop={doppler_r:.3f}  "
                  f"GS_err={triang_err:.0f}m")

        db = 10 * np.log10(max(inten, 1e-30) / 1e-12)
        # Onboard bearing usable: per-line gate. Guidance and rendezvous still read snr_db.
        in_follow = line_ok and (db >= cfg.follow_db_threshold)

        if dist < cfg.rendezvous_radius:
            reached = True
            end_reason = "geometric"
            if publisher: publisher.publish_event(t, "rendezvous", f"Geometric rendezvous (dist={dist:.1f}m)")
            break

        if in_follow:
            if db >= rdv_db:
                reached = True
                end_reason = "acoustic_db"
                if publisher: publisher.publish_event(t, "rendezvous", f"Acoustic DB rendezvous ({db:.1f}dB)")
                break
            if snr_db >= cfg.rendezvous_snr_db:
                reached = True
                end_reason = "acoustic_snr"
                if publisher: publisher.publish_event(t, "rendezvous", f"Acoustic SNR rendezvous ({snr_db:.1f}dB)")
                break

        # ── Follow phase direction — beamformer DOA only (no omniscient position) ──
        # Both follow phase and search modes use beamformer DOA, matching the
        # operational algorithm of Zaritskyi et al. 2025 (Conclusion 7):
        # Paper, paraphrased: bring the follower UAV to the target at a distance that
        #  allows the infrared camera to work, guided by acoustic bearing.

        if not in_follow:
            # ── Ground-station search mode ──
            # The follower cannot hear the target over its own noise.
            # Vector toward the latest GS network triangulated position.
            desired_direction = search_direction(gs_est_xy, uav_pos)

            # If the EKF was running but we lost the signal, just predict forward
            if cfg.use_ekf and tracker.is_initialised:
                tracker.predict()
        else:
            # ── Autonomous Acoustic Follow Mode ──
            # The follower is close enough to use its onboard mic array.
            # Per-line snapshots at the per-line SNR, coloured noise, N = τ_int·Δf; the beamformer
            # output carries the measurement noise (no extra steering-noise draw)
            doa = estimate_doa_lines(src_e, uav_pos, rx_lines, cov_fn, n_snap, rng,
                                     offsets=onboard_offsets, mode=cfg.beamformer_mode)
            if np.linalg.norm(doa) > 1e-12:
                desired_direction = doa.copy()
            else:
                desired_direction = prev_direction.copy() if np.linalg.norm(prev_direction) > 1e-12 else np.zeros(3)

            # ── EKF: update tracker, then blend bearing → 3D direction ──
            if cfg.use_ekf and np.linalg.norm(desired_direction) > 1e-6:
                az_meas = float(np.arctan2(desired_direction[1], desired_direction[0]))
                el_meas = float(np.arcsin(np.clip(desired_direction[2], -1.0, 1.0)))
                sigma_doa = float(sigma_onboard)

                if not tracker.is_initialised and gs_tracker.is_initialised:
                    # Start from the GS track (2-D position, velocity
                    # and covariance) and a height prior from the target band (cfg source AGL
                    # band, uniform: mean, std = width/√12); vz 0 ± EKF_VZ_PRIOR. Then update
                    # with this bearing. Small prior → the EKF's consistent regime.
                    gx, gP = gs_tracker.state_at(t)
                    z_mid = 0.5 * (cfg.source_agl_min + cfg.source_agl_max)
                    z_std = (cfg.source_agl_max - cfg.source_agl_min) / math.sqrt(12.0)
                    x0 = np.array([gx[0], gx[1], terrain.terrain_z(gx[0], gx[1]) + z_mid,
                                   gx[2], gx[3], 0.0])
                    P0 = np.zeros((6, 6))
                    idx = [0, 1, 3, 4]                      # GS order [px, py, vx, vy]
                    P0[np.ix_(idx, idx)] = gP
                    P0[2, 2] = z_std ** 2
                    P0[5, 5] = EKF_VZ_PRIOR ** 2
                    tracker.initialise_state(x0, P0)
                    tracker.update(uav_pos, az_meas, el_meas,
                                   sigma_az=sigma_doa, sigma_el=float(sigma_el_onboard))
                elif not tracker.is_initialised:
                    # Fallback (no GS track yet): bearing start, range to the GS fix (100 m
                    # minimum) or cfg.ekf_r_prior; sigma ±40 % / ±20 % (floors 500 / 250 m).
                    gs_3d = np.array([gs_est_xy[0], gs_est_xy[1], uav_pos[2]])
                    gs_range = float(np.linalg.norm(gs_3d - uav_pos))
                    r_init = max(gs_range, 100.0) if gs_fix_valid else _ekf_r_prior
                    sig_xy = max(r_init * 0.40, 500.0)   # ±40 % range uncertainty
                    sig_z = max(r_init * 0.20, 250.0)
                    tracker.initialise(uav_pos, az_meas, el_meas,
                                       r_prior=r_init, sigma_xy=sig_xy, sigma_z=sig_z)
                else:
                    tracker.predict()
                    tracker.update(uav_pos, az_meas, el_meas,      # own σ_el
                                    sigma_az=sigma_doa, sigma_el=float(sigma_el_onboard))

                # ── EKF soft-blend (no hard switch) ──────────────────
                desired_direction, prev_los = blend_direction(
                    desired_direction, uav_pos, initialised=tracker.is_initialised,
                    est_pos=tracker.position, position_std=tracker.position_std, prev_los=prev_los,
                    convergence_threshold=cfg.ekf_convergence_threshold,
                    blend_exponent=cfg.ekf_blend_exponent, use_pn=cfg.use_proportional_nav,
                    pn_gain=cfg.pn_gain, dt=cfg.dt)

            # ── Horizontal offset: EKF observability only ────────────────────────
            observability_offset(
                desired_direction, offset_state, t=t, snr_db=snr_db, enabled=cfg.enable_obs_manoeuvre,
                not_observing=(cfg.use_ekf and tracker.is_initialised and not tracker._is_observable),
                large_active_prev=alt_state.large_active, snr_gate_db=cfg.obs_snr_gate_db,
                wait_s=cfg.obs_wait_s, az_offset_deg=cfg.obs_az_offset_deg)

        # ── Altitude controller (two-tier) ────────────────────────────────────
        alt_dec = step_altitude_control(
            state=alt_state,
            cfg=cfg,
            t=t,
            uav_pos=uav_pos,
            terrain_z=terrain.terrain_z(uav_pos[0], uav_pos[1]),
            inten=inten,
            snr_db=snr_db,
            is_los=is_los,
            in_follow=in_follow,
            desired_direction=desired_direction,
            int_history=int_l,
            snr_history=snr_l,
            ekf_initialised=tracker.is_initialised,
            ekf_position=tracker.position,
            gs_est_xy=gs_est_xy,
        )

        # ── Onboard EKF re-seed: no accepted update for ekf_reseed_gap_s (coasting in
        # ground-station search mode, or gate lockout) → reset; the next usable bearing restarts
        # the filter from the GS track + height prior. ──
        if cfg.use_ekf and tracker.is_initialised:
            if not _ekf_was_init or tracker.n_accepted > _ekf_n_acc:
                _ekf_last_accept_t = t
            elif t - _ekf_last_accept_t > cfg.ekf_reseed_gap_s:
                tracker.reset()
            _ekf_n_acc = tracker.n_accepted

        # EKF Convergence Annotation
        if cfg.use_ekf:
            prev_ekf = getattr(tracker, '_prev_converged', False)
            if tracker.is_converged and not prev_ekf:
                if publisher: publisher.publish_event(t, "ekf_convergence", "EKF Tracker Converged")
            tracker._prev_converged = tracker.is_converged

        # Altitude Manoeuvre Annotation
        prev_alt_large = getattr(alt_state, '_prev_large', False)
        if alt_state.large_active and not prev_alt_large:
            if publisher: publisher.publish_event(t, "alt_manoeuvre", "Large altitude manoeuvre triggered")
        elif not alt_state.large_active and prev_alt_large:
            if publisher: publisher.publish_event(t, "alt_manoeuvre", "Large altitude manoeuvre ended")
        alt_state._prev_large = alt_state.large_active

        # ── Log beamformer DOA azimuth/elevation vs truth ──
        true_dir = src - uav_pos
        true_dist = np.linalg.norm(true_dir)
        if true_dist > 1e-6 and np.linalg.norm(desired_direction) > 1e-6:
            true_unit = true_dir / true_dist
            cos_err = np.clip(np.dot(desired_direction, true_unit)
                              / (np.linalg.norm(desired_direction)), -1.0, 1.0)
            doa_err = float(np.arccos(cos_err))
        else:
            doa_err = 0.0
        doa_az = float(np.arctan2(desired_direction[1], desired_direction[0])) if np.linalg.norm(desired_direction) > 1e-6 else 0.0
        doa_el = float(np.arcsin(np.clip(desired_direction[2], -1.0, 1.0))) if np.linalg.norm(desired_direction) > 1e-6 else 0.0
        doa_az_l.append(doa_az)
        doa_el_l.append(doa_el)
        doa_err_l.append(doa_err)

        # EKF logs
        ekf_pos = tracker.position
        ekf_vel = tracker.velocity
        ekf_std = tracker.position_std if tracker.is_initialised else float('nan')
        ekf_err = float(np.linalg.norm(ekf_pos - src)) if tracker.is_initialised else float('nan')
        ekf_pos_l.append(ekf_pos)
        ekf_vel_l.append(ekf_vel)
        ekf_std_l.append(ekf_std)
        ekf_err_l.append(ekf_err)

        # ── Real-time metrics publishing (Grafana) ──────────────────────
        if publisher is not None:
            publisher.publish_step(
                t,
                src=src,
                uav=uav_pos,
                dist=dist,
                is_los=is_los,
                agl=agl,
                src_agl=src_agl,
                inten=inten,
                snr_db=snr_db,
                doppler=doppler_r,
                self_noise_spl=self_spl_effective,
                src_speed=speed_func(t),
                uav_speed=follower_speed_func(t),
                gs_triang_err=triang_err,
                doa_err_deg=float(np.degrees(doa_err)),
                ekf_err=ekf_err,
                ekf_std=ekf_std,
                reached=reached,
                in_follow=in_follow,
            )
            # Per-station intensities (published every 5 steps, matching GS update cadence)
            if step % 5 == 0:
                publisher.publish_gs_intensities(t, gs_int)

        # ── Processing latency: use stale DOA ──
        doa_buffer.append(desired_direction.copy())
        if len(doa_buffer) > latency_steps:
            direction = doa_buffer[-latency_steps]
        else:
            direction = doa_buffer[0]

        # ── Flight dynamics: constrain turn rate and climb/descent ──
        uav_speed_raw = follower_speed_func(t)
        uav_speed = uav_speed_raw * maneuver_speed_factor(prev_direction, direction)
        direction = constrain_direction(
            prev_direction, direction, envelope, uav_speed, cfg.dt,
        )

        # prev_uav = pose at the start of this step (before the move and the altitude edits),
        # so next step's (uav_pos - prev_uav) / dt is the real follower velocity (backward
        # difference, like source_vel); copied after the move it would hold only the altitude
        # clamps (~0-10 m/s): hover self-noise, no wing/flow noise and no follower Doppler.
        prev_uav = uav_pos.copy()
        uav_pos = uav_pos + direction * uav_speed * cfg.dt
        prev_direction = direction
        prev_src = src.copy()

        min_z = terrain.terrain_z(uav_pos[0], uav_pos[1]) + cfg.safety_agl
        if uav_pos[2] < min_z:
            uav_pos[2] = min_z

        # ── Vertical control: rate-limited, ceiling-clamped altitude tracking ──
        terrain_z_here = terrain.terrain_z(uav_pos[0], uav_pos[1])
        target_z = altitude_target(
            uav_z=uav_pos[2], terrain_z_here=terrain_z_here, min_z=min_z, uav_agl=uav_agl,
            max_agl=cfg.max_agl, db=db, dist=dist, rendezvous_radius=cfg.rendezvous_radius,
            alt_lead_m=cfg.ekf_alt_lead_m, converged=(cfg.use_ekf and tracker.is_converged),
            ekf_z=tracker.position[2], dec=alt_dec, el_integral=alt_state.el_integral)

        # Apply vertical speed limit (climb/descent from flight envelope)
        max_climb   = envelope.max_climb_rate   * cfg.dt   # m per step up
        max_descent = envelope.max_descent_rate * cfg.dt   # m per step down
        dz = target_z - uav_pos[2]
        dz = np.clip(dz, -max_descent, max_climb)
        uav_pos[2] += dz

        uav_pos[0] = np.clip(uav_pos[0], terrain.x_min + 100, terrain.x_max - 100)
        uav_pos[1] = np.clip(uav_pos[1], terrain.y_min + 100, terrain.y_max - 100)

        clamped_speed = max(0.0, min(5.0, cfg.playback_speed))
        if clamped_speed > 0.0:
            import time
            time.sleep(cfg.dt / clamped_speed)

        t += cfg.dt
        step += 1

    tag = "✓ RENDEZVOUS" if reached else "✗ NOT reached"
    reason_str = f" [{end_reason}]" if end_reason else ""
    print(f"\n{tag}{reason_str} at t={times[-1]:.1f}s, final dist={dist_l[-1]:.1f}m")

    if publisher is not None:
        publisher.publish_event(
            times[-1],
            "rendezvous" if reached else "simulation_end",
            f"{tag}{reason_str} dist={dist_l[-1]:.1f}m",
        )
        publisher.close()

    return SimResult(
        times=np.array(times),
        src_log=np.array(src_l),
        uav_log=np.array(uav_l),
        dist_log=np.array(dist_l),
        int_log=np.array(int_l),
        los_log=np.array(los_l),
        agl_log=np.array(agl_l),
        src_agl_log=np.array(src_agl_l),
        src_speed_log=np.array(spd_l),
        uav_speed_log=np.array(uav_spd_l),
        gs_triang_error_log=np.array(gs_err_l),
        dist_2d_log=np.array(dist_2d_l),
        est_dist_2d_log=np.array(est_dist_2d_l),
        gs_track_pos_log=np.array(gst_pos_l).reshape(-1, 2),
        gs_track_cov_log=np.array(gst_cov_l).reshape(-1, 2, 2),
        gs_track_err_log=np.array(gst_err_l),
        gs_track_nees_log=np.array(gst_nees_l),
        gs_intensity_log=np.array(gs_int_l),
        snr_log=np.array(snr_l),
        snr_line_log=np.array(snr_line_l),
        snr_line_best_log=np.array(snr_line_best_l),
        doa_sigma_log=np.array(doa_sigma_l),
        doa_sigma_el_log=np.array(doa_sigma_el_l),
        array_gain_bartlett_log=np.array(ag_bart_l),
        array_gain_mvdr_log=np.array(ag_mvdr_l),
        array_spl_log=np.array(array_spl_l),
        mic_overload_log=np.array(mic_overload_l, dtype=bool),
        doppler_log=np.array(doppler_l),
        self_noise_spl_log=np.array(self_noise_l),
        doa_az_log=np.array(doa_az_l),
        doa_el_log=np.array(doa_el_l),
        doa_error_log=np.array(doa_err_l),
        ekf_pos_log=np.array(ekf_pos_l),
        ekf_vel_log=np.array(ekf_vel_l),
        ekf_std_log=np.array(ekf_std_l),
        ekf_err_log=np.array(ekf_err_l),
        reached=reached,
        end_reason=end_reason,
        source_speed=scenario["source_speed"],
        uav_speed=uav_speed_base,
        source_altitude_agl=scenario["source_agl"],
        uav_altitude_agl=uav_agl,
        waypoints=scenario["waypoints"],
        ground_stations=gs,
        rng_seed=scenario["rng_seed"],
    )
