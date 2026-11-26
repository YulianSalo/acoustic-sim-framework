"""
Tracking-UAV (follower) guidance: two-tier altitude controller and direction helpers.

The guidance only sets the measurement geometry of the onboard array (where the tracking UAV
flies); it is part of the simulation set-up, not a method evaluated in the paper. Some inputs
are simulation truth (line of sight, the true source distance for the altitude lead).

Priority chain (high → low, applied when EKF is not converged):
  1. Large manoeuvre  — ±50–500 m exploratory excursions.
                        Unifies the former brutal-override and plateau-escape.
                        Has direction memory, in-flight extension when signal
                        improves, and a 15 % intensity-drop reversal.
  2. Regression       — return to altitude of historical peak SNR when signal
                        has degraded by more than obs_regression_threshold.
  3. Small tuning     — range-proportional dither (70–250 m) with gradient-
                        following direction memory; serves as fine altitude tuning.
  4. Elevation integral — continuous DOA elevation EMA → altitude offset.

When the EKF has converged the caller uses the EKF altitude target + el_boost
and ignores the large / regression / small outputs.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class AltitudeState:
    """Persistent controller state, mutated in-place each step."""

    # ── Peak-signal memory (LOS-gated) ───────────────────────────
    peak_snr_db: float = -999.0
    peak_snr_z: float = 0.0           # absolute z (m) at best SNR seen so far

    # ── Large manoeuvre (unified brutal-override + plateau-escape) ─
    large_active: bool = False
    large_sign: float = 1.0            # +1 climb, −1 dive
    large_target_z: float = 0.0       # absolute altitude target
    large_start_t: float = -9999.0
    large_end_t: float = -1.0
    last_large_t: float = -9999.0
    snr_at_trigger: float = -999.0    # SNR when manoeuvre was triggered
    inten_at_trigger: float = 1e-30   # intensity when manoeuvre was triggered
    snr_at_end: float = -999.0        # SNR sampled when hold expires (direction memory)
    snr_end_pending: bool = False      # flag: sample snr_at_end when large_end_t passes
    reversal_count: int = 0           # debounce counter for 15 % drop reversal
    extending: bool = False           # True while hold is being extended step-by-step

    # ── Small tuning (gradient-following dither) ─────────────────
    small_sign: float = 1.0
    small_phase_t: float = -9999.0    # sim time when current phase started
    small_snr_at_phase: float = -999.0  # SNR at phase start (for direction evaluation)

    # ── Regression recovery ──────────────────────────────────────
    regression_active: bool = False
    regression_target_z: float = 0.0
    regression_start_t: float = -9999.0
    regression_end_t: float = -1.0
    last_regression_t: float = -9999.0

    # ── DOA elevation integral (leaky EMA → altitude offset) ─────
    el_integral: float = 0.0

    # ── Early-exit debounce (shared across large and regression) ──
    exit_fall_count: int = 0


@dataclass
class AltitudeDecision:
    """Altitude corrections for the caller to apply this step."""
    large_target_z: float = 0.0       # absolute z target (valid when large_active)
    regression_target_z: float = 0.0  # absolute z target (valid when regression_active)
    small_boost: float = 0.0          # signed delta from cruise_z
    el_boost: float = 0.0             # elevation-integral delta from cruise_z
    large_active: bool = False
    regression_active: bool = False


# ── Internal helpers ───────────────────────────────────────────

def _headroom(uav_z: float, terrain_z: float, sign: float,
              max_agl: float, safety_agl: float) -> float:
    """Remaining altitude budget in the requested direction."""
    if sign > 0:
        return (terrain_z + max_agl) - uav_z
    return uav_z - (terrain_z + safety_agl)


def _el_range(ekf_initialised: bool, ekf_position: np.ndarray,
              uav_pos: np.ndarray, gs_est_xy: np.ndarray) -> float:
    if ekf_initialised:
        r = float(np.linalg.norm(ekf_position - uav_pos))
    else:
        gs3d = np.array([gs_est_xy[0], gs_est_xy[1], uav_pos[2]])
        r = float(np.linalg.norm(gs3d - uav_pos))
        if r < 100.0:
            r = 2000.0
    return float(np.clip(r, 100.0, 20000.0))


# ── Public API ─────────────────────────────────────────────────

def step_altitude_control(
    state: AltitudeState,
    cfg,                            # SimConfig — accessed by attribute
    t: float,
    uav_pos: np.ndarray,
    terrain_z: float,
    inten: float,
    snr_db: float,
    is_los: bool,
    in_follow: bool,
    desired_direction: np.ndarray,
    int_history: list,
    snr_history: list,
    ekf_initialised: bool,
    ekf_position: np.ndarray,
    gs_est_xy: np.ndarray,
) -> AltitudeDecision:
    """Advance the altitude controller one step. Mutates *state* in-place.

    Called every simulation step regardless of in_follow — the function
    gates its own sub-systems appropriately.
    """
    dt = cfg.dt
    dec = AltitudeDecision()
    snr_allows = snr_db < cfg.obs_alt_snr_gate_db

    # ── 1. Peak-SNR memory (LOS only — NLOS spikes corrupt the target) ──
    if snr_db > state.peak_snr_db and is_los:
        state.peak_snr_db = snr_db
        state.peak_snr_z = uav_pos[2]

    # ── 2. DOA elevation integral → el_boost ─────────────────────
    if in_follow and np.linalg.norm(desired_direction) > 1e-6:
        el_angle = float(np.arcsin(np.clip(desired_direction[2], -1.0, 1.0)))
        state.el_integral = (
            cfg.el_integral_decay * state.el_integral
            + (1.0 - cfg.el_integral_decay) * el_angle
        )
    else:
        state.el_integral *= cfg.el_integral_decay

    el_r = _el_range(ekf_initialised, ekf_position, uav_pos, gs_est_xy)
    dec.el_boost = float(np.clip(
        el_r * np.tan(np.clip(state.el_integral, -np.pi / 3.0, np.pi / 3.0)),
        -cfg.el_integral_max_boost_m, cfg.el_integral_max_boost_m,
    ))

    # ── 3. Large-manoeuvre trigger ────────────────────────────────
    # Trigger A: intensity actively dropping (>5 % over 20 s)
    brutal_window = int(20.0 / dt)
    intensity_decreasing = (
        len(int_history) > brutal_window
        and inten < int_history[-brutal_window] * 0.95
    )

    # Trigger B: no dB growth over plateau window
    plateau_steps = int(cfg.obs_plateau_window_s / dt)
    no_plateau_growth = False
    if len(int_history) > plateau_steps and (t - state.last_large_t) >= cfg.obs_plateau_hold_s:
        db_now  = 10.0 * np.log10(max(inten, 1e-30) / 1e-12)
        db_past = 10.0 * np.log10(max(int_history[-plateau_steps], 1e-30) / 1e-12)
        snr_past = snr_history[-plateau_steps] if len(snr_history) > plateau_steps else snr_db
        no_plateau_growth = (
            (db_now - db_past) < cfg.obs_plateau_growth_db
            and (snr_db - snr_past) < cfg.obs_plateau_growth_db
        )

    large_cooldown = (t - state.last_large_t) >= cfg.obs_wait_s
    if (in_follow and snr_allows and large_cooldown and not state.large_active
            and (intensity_decreasing or no_plateau_growth)):
        # Direction memory: if last manoeuvre ended worse than it started, flip
        if state.snr_at_end > -990.0 and state.snr_at_end < state.snr_at_trigger:
            state.large_sign *= -1.0

        # Headroom — flip if chosen direction has no room
        room = _headroom(uav_pos[2], terrain_z, state.large_sign,
                         cfg.max_agl, cfg.safety_agl)
        if room < 50.0:
            state.large_sign *= -1.0
            room = _headroom(uav_pos[2], terrain_z, state.large_sign,
                             cfg.max_agl, cfg.safety_agl)

        magnitude = min(cfg.obs_plateau_boost_m, max(room - 10.0, 50.0))
        state.large_target_z = uav_pos[2] + magnitude * state.large_sign
        state.large_active = True
        state.large_start_t = t
        state.large_end_t = t + cfg.obs_plateau_hold_s
        state.last_large_t = t
        state.snr_at_trigger = snr_db
        state.inten_at_trigger = max(inten, 1e-30)
        state.snr_end_pending = True
        state.extending = False
        state.reversal_count = 0
        # Reset small phase so it re-initialises cleanly after large ends
        state.small_phase_t = -9999.0
        state.small_snr_at_phase = -999.0

    # ── 4. Large-manoeuvre: in-flight extension and reversal ─────
    if state.large_active:
        # Sample SNR when hold first expires (direction memory for next trigger)
        if state.snr_end_pending and t >= state.large_end_t:
            state.snr_at_end = snr_db
            state.snr_end_pending = False

        guard_elapsed = (t - state.large_start_t) >= cfg.obs_alt_early_exit_min_s

        # 15 % intensity-drop reversal (armed after guard, debounced N steps)
        if guard_elapsed and t < state.large_end_t:
            drop = (state.inten_at_trigger - inten) / state.inten_at_trigger
            if drop > 0.15:
                state.reversal_count += 1
            else:
                state.reversal_count = 0
            if state.reversal_count >= cfg.obs_alt_exit_confirm_steps:
                state.large_sign *= -1.0
                room = _headroom(uav_pos[2], terrain_z, state.large_sign,
                                 cfg.max_agl, cfg.safety_agl)
                magnitude = min(cfg.obs_plateau_boost_m, max(room - 10.0, 50.0))
                state.large_target_z = uav_pos[2] + magnitude * state.large_sign
                # Restart hold from reversal point
                state.large_start_t = t
                state.large_end_t = t + cfg.obs_plateau_hold_s
                state.snr_at_trigger = snr_db
                state.inten_at_trigger = max(inten, 1e-30)
                state.snr_end_pending = True
                state.reversal_count = 0

        # Extension: once the initial hold expires, extend step-by-step while
        # both intensity and SNR are still improving relative to trigger values.
        if t >= state.large_end_t:
            ref_steps = max(1, int(5.0 / dt))
            inten_growing = len(int_history) >= ref_steps and inten > int_history[-ref_steps]
            if inten_growing and snr_db > state.snr_at_trigger:
                state.large_end_t = t + dt   # one more step
                state.extending = True
            else:
                state.extending = False
                state.large_active = False

        if state.large_active:
            dec.large_active = True
            dec.large_target_z = state.large_target_z

    # ── 5. Early exit (large and regression share the counter) ───
    fall_steps = max(1, int(cfg.obs_alt_exit_fall_s / dt))
    if len(snr_history) >= fall_steps and len(int_history) >= fall_steps:
        _falling = (snr_db < snr_history[-fall_steps]) and (inten < int_history[-fall_steps])
        state.exit_fall_count = state.exit_fall_count + 1 if _falling else 0
        if state.exit_fall_count >= cfg.obs_alt_exit_confirm_steps:
            if state.large_active and (t - state.large_start_t) >= cfg.obs_alt_early_exit_min_s:
                state.large_active = False
                dec.large_active = False
            if state.regression_active and (t - state.regression_start_t) >= cfg.obs_alt_early_exit_min_s:
                state.regression_active = False
    else:
        state.exit_fall_count = 0

    # ── 6. Regression recovery ───────────────────────────────────
    reg_db = -10.0 * np.log10(max(1.0 - cfg.obs_regression_threshold, 1e-9))
    reg_cooldown = (t - state.last_regression_t) >= cfg.obs_regression_hold_s
    if (not dec.large_active
            and not state.regression_active
            and state.peak_snr_db > -990.0
            and snr_db < state.peak_snr_db - reg_db
            and abs(uav_pos[2] - state.peak_snr_z) > 50.0
            and reg_cooldown):
        state.regression_target_z = state.peak_snr_z
        state.regression_active = True
        state.regression_start_t = t
        state.regression_end_t = t + cfg.obs_regression_hold_s
        state.last_regression_t = t

    if state.regression_active:
        if t >= state.regression_end_t:
            state.regression_active = False
        else:
            dec.regression_active = True
            dec.regression_target_z = state.regression_target_z

    # ── 7. Small tuning (gradient-following, range-proportional) ─
    # Fires only when no higher-priority manoeuvre is active.
    if not dec.large_active and not dec.regression_active and snr_allows and in_follow:
        phase_s = cfg.obs_probe_steps * dt
        if t >= state.small_phase_t + phase_s:
            # Phase complete: flip direction if SNR deteriorated this phase
            if state.small_snr_at_phase > -990.0 and snr_db < state.small_snr_at_phase:
                state.small_sign *= -1.0
            state.small_phase_t = t
            state.small_snr_at_phase = snr_db

        r = _el_range(ekf_initialised, ekf_position, uav_pos, gs_est_xy)
        _scale = np.clip(r / 2000.0, 0.25, 2.0)
        dec.small_boost = cfg.obs_alt_boost_m * _scale * state.small_sign

    return dec


# ═══════════════════════════════════════════════════════════════════════════
# Guidance building blocks called by run_scenario (terrain_uav_poc/simulation.py). Pure
# functions + OffsetState, no random draws. Note: the altitude lead uses the true source
# distance ``dist`` (simulation truth).
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class OffsetState:
    """Sustained-offset state: sign of the azimuth offset, time of the next flip (never reset)."""

    sign: float = 1.0
    flip_t: float = -1.0


def search_direction(gs_xy: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Unit vector from ``pos`` toward the ground-network estimate ``gs_xy`` at the vehicle's own
    height (no detection)."""
    gs_target = np.array([gs_xy[0], gs_xy[1], pos[2]])
    d3d = gs_target - pos
    direction = d3d / max(np.linalg.norm(d3d), 1e-9)
    return direction


def blend_direction(direction: np.ndarray, pos: np.ndarray, *, initialised: bool,
                    est_pos: np.ndarray, position_std: float, prev_los: np.ndarray,
                    convergence_threshold: float, blend_exponent: float, use_pn: bool,
                    pn_gain: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """EKF soft-blend + proportional navigation. Returns ``(direction, prev_los)``; ``direction`` is
    the input object when nothing is blended. ``initialised``, ``est_pos``, ``position_std`` are the
    tracker's values; ``prev_los`` is the previous line-of-sight unit vector (zeros at start)."""
    if initialised:
        raw_w = np.clip(
            1.0 - position_std / convergence_threshold,
            0.0, 1.0,
        )
        ekf_weight = float(raw_w ** blend_exponent)
        if ekf_weight > 0.0:
            d3d_ekf = est_pos - pos
            d3d_norm = np.linalg.norm(d3d_ekf)
            if d3d_norm > 1e-6:
                ekf_dir = d3d_ekf / d3d_norm

                # ── Improvement 2: Proportional Navigation ───────────────
                if use_pn and np.linalg.norm(prev_los) > 1e-6:
                    los_rate = (ekf_dir - prev_los) / dt
                    pn_dir = ekf_dir + pn_gain * dt * los_rate
                    pn_norm = np.linalg.norm(pn_dir)
                    ekf_dir = pn_dir / pn_norm if pn_norm > 1e-6 else ekf_dir
                prev_los = ekf_dir.copy()

                # Blend: pure bearing → EKF/PN direction
                blended = (1.0 - ekf_weight) * direction + ekf_weight * ekf_dir
                b_norm = np.linalg.norm(blended)
                if b_norm > 1e-6:
                    direction = blended / b_norm
    else:
        ekf_weight = 0.0
    return direction, prev_los


def observability_offset(direction: np.ndarray, state: OffsetState, *, t: float, snr_db: float,
                         enabled: bool, not_observing: bool, large_active_prev: bool,
                         snr_gate_db: float, wait_s: float, az_offset_deg: float) -> None:
    """Sustained horizontal azimuth offset while the tracker is not observable: rotates
    ``direction[:2]`` in place and renormalises it, mutates ``state``. No-op unless ``enabled`` and
    ``direction`` is non-zero. ``large_active_prev`` is the altitude controller's flag of the
    previous step (the controller runs later in the step)."""
    if enabled and np.linalg.norm(direction) > 1e-6:
        snr_allows_manoeuvre = snr_db < snr_gate_db
        if snr_allows_manoeuvre and not_observing and not large_active_prev:
            if state.flip_t < 0:
                state.flip_t = t + wait_s
            elif t >= state.flip_t:
                state.sign *= -1.0
                state.flip_t = t + wait_s
            daz = np.radians(az_offset_deg * state.sign)
            cos_d, sin_d = np.cos(daz), np.sin(daz)
            dx, dy = direction[0], direction[1]
            direction[0] = dx * cos_d - dy * sin_d
            direction[1] = dx * sin_d + dy * cos_d
            h_norm = np.linalg.norm(direction[:2])
            if h_norm > 1e-12:
                direction[:2] /= h_norm


def altitude_target(*, uav_z: float, terrain_z_here: float, min_z: float, uav_agl: float,
                    max_agl: float, db: float, dist: float, rendezvous_radius: float,
                    alt_lead_m: float, converged: bool, ekf_z: float, dec: AltitudeDecision,
                    el_integral: float) -> float:
    """Altitude setpoint, clipped to ``[min_z, terrain + max_agl]``. Priority: converged EKF +
    elevation boost, large manoeuvre, regression, elevation integral, cruise + small boost. ``dist``
    is the true source distance (simulation truth); ``ekf_z`` is read only when ``converged``."""
    cruise_z  = terrain_z_here + uav_agl
    max_z     = terrain_z_here + max_agl
    proximity = np.clip((db - 15) / 10, 0.0, 1.0)

    # Priority (high → low):
    #   EKF converged → EKF blend + el_boost
    #   large manoeuvre active → large_target_z
    #   regression active → regression_target_z
    #   el_integral > 1° → cruise + el_boost
    #   otherwise → cruise + small_boost (gradient-following dither)
    if converged:
        ekf_alt = float(np.clip(ekf_z, uav_z - 500.0, uav_z + 500.0))
        range_fraction = np.clip(dist / max(rendezvous_radius * 5.0, 1.0), 0.0, 1.0)
        altitude_lead = alt_lead_m * proximity * range_fraction
        target_z = cruise_z * (1 - proximity) + (ekf_alt + altitude_lead) * proximity
        target_z += dec.el_boost
    elif dec.large_active:
        target_z = dec.large_target_z
    elif dec.regression_active:
        target_z = dec.regression_target_z
    elif abs(el_integral) > np.radians(1.0):
        target_z = cruise_z + dec.el_boost
    else:
        target_z = cruise_z + dec.small_boost

    target_z = np.clip(target_z, min_z, max_z)
    return target_z
