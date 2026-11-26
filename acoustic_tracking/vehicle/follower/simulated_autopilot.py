"""
Flight-envelope constraints for a quadplane (hybrid VTOL) follower UAV.

The vehicle in the simulation is a fixed-wing quadplane: four rotors
mounted on arms provide multirotor-style vertical take-off, hover, and
direct thrust vectoring, while the fixed wings supply aerodynamic lift
at cruise speed.

This gives two regimes of agility that are blended together:

1. **Rotor authority (low speed / tight manoeuvre)**
   The rotors can produce differential thrust regardless of airspeed,
   giving a minimum turn rate of omega_min (default 30 deg/s).
   Climb / descent rate is set by rotor thrust-to-weight ratio.

2. **Aerodynamic bank turn (high speed)**
   When the wing-generated centripetal force exceeds the rotor floor,
   the bank-angle formula applies:
       omega = g * tan(phi_max) / v
   A high bank angle (default 55 deg) is achievable because the rotors
   unload the need for pure coordinated flight.

The effective turn rate is: omega = max(omega_rotor_floor,
                                         g * tan(phi_max) / v)

This means at 80 m/s the quadplane achieves ~30 deg/s (vs ~5 deg/s for
a pure fixed-wing at 35 deg bank), giving realistically aggressive follow phase.

Climb / descent rates are also elevated relative to a pure fixed-wing
because the rotors provide direct vertical thrust authority:
    climb    12 m/s  (vs 8 m/s for fixed-wing)
    descent  10 m/s  (vs 5 m/s — no vortex-ring risk with fixed rotors)

Reference values are consistent with commercial quadplanes such as the
Wingcopter 178, Vertical Aerospace ALIA, and similar platforms.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass

G = 9.80665  # m/s²


@dataclass
class FlightEnvelope:
    """Kinematic limits for a quadplane (multirotor + fixed wing)."""
    max_bank_deg: float = 55.0       # degrees -- high bank OK (rotors assist)
    max_climb_rate: float = 12.0     # m/s -- rotor direct thrust
    max_descent_rate: float = 10.0   # m/s -- no vortex-ring risk
    max_forward_accel: float = 6.0   # m/s^2 (~0.6 g, rotors + wing thrust)
    min_turn_rate_deg: float = 30.0  # deg/s floor -- direct rotor authority

    @property
    def max_bank_rad(self) -> float:
        return np.radians(self.max_bank_deg)

    @property
    def min_turn_rate_rad(self) -> float:
        return np.radians(self.min_turn_rate_deg)

    def max_turn_rate(self, speed: float) -> float:
        """Effective heading rate (rad/s) at given airspeed.

        Blends rotor floor with aerodynamic bank-turn:
            omega = max(omega_floor, g * tan(phi_max) / v)
        """
        speed = max(speed, 1.0)
        omega_wing = G * np.tan(self.max_bank_rad) / speed
        return max(omega_wing, self.min_turn_rate_rad)


def constrain_direction(current_dir: np.ndarray,
                        desired_dir: np.ndarray,
                        envelope: FlightEnvelope,
                        speed: float,
                        dt: float) -> np.ndarray:
    """Apply quadplane flight-envelope constraints to a desired direction.

    Parameters
    ----------
    current_dir : np.ndarray (3,)
        Current unit velocity direction (may be zero on first step).
    desired_dir : np.ndarray (3,)
        Desired unit direction toward target / DOA bearing.
    envelope : FlightEnvelope
        Aircraft kinematic limits.
    speed : float
        Current airspeed (m/s).
    dt : float
        Simulation time step (s).

    Returns
    -------
    constrained_dir : np.ndarray (3,)
        Achievable unit direction after applying rate limits.
    """
    desired_norm = np.linalg.norm(desired_dir)
    if desired_norm < 1e-12:
        return current_dir.copy()
    desired_unit = desired_dir / desired_norm

    current_norm = np.linalg.norm(current_dir)
    if current_norm < 1e-12:
        return _clamp_vertical(desired_unit, speed, envelope)

    current_unit = current_dir / current_norm

    # -- Horizontal heading rate limit (rotor-assisted) --
    cur_h = current_unit[:2]
    des_h = desired_unit[:2]
    cur_h_norm = np.linalg.norm(cur_h)
    des_h_norm = np.linalg.norm(des_h)

    if cur_h_norm > 1e-12 and des_h_norm > 1e-12:
        cur_h_u = cur_h / cur_h_norm
        des_h_u = des_h / des_h_norm

        cos_a = np.clip(np.dot(cur_h_u, des_h_u), -1.0, 1.0)
        angle = np.arccos(cos_a)

        max_angle = envelope.max_turn_rate(speed) * dt

        if angle > max_angle and angle > 1e-9:
            cross = cur_h_u[0] * des_h_u[1] - cur_h_u[1] * des_h_u[0]
            sign = 1.0 if cross >= 0 else -1.0
            cos_m = np.cos(sign * max_angle)
            sin_m = np.sin(sign * max_angle)
            new_h = np.array([
                cur_h_u[0] * cos_m - cur_h_u[1] * sin_m,
                cur_h_u[0] * sin_m + cur_h_u[1] * cos_m,
            ])
            result = np.array([new_h[0], new_h[1], desired_unit[2]])
        else:
            result = desired_unit.copy()
    else:
        result = desired_unit.copy()

    # -- Vertical rate limit --
    result = _clamp_vertical(result, speed, envelope)

    n = np.linalg.norm(result)
    if n > 1e-12:
        result /= n
    return result


def _clamp_vertical(direction: np.ndarray,
                    speed: float,
                    envelope: FlightEnvelope) -> np.ndarray:
    """Clamp vertical component to honour climb / descent rate limits."""
    out = direction.copy()
    if speed < 1e-6:
        return out
    vz = speed * out[2]
    if vz > envelope.max_climb_rate:
        out[2] = envelope.max_climb_rate / speed
    elif vz < -envelope.max_descent_rate:
        out[2] = -envelope.max_descent_rate / speed
    return out


# ── Follower speed helpers ────────────────────────────────
# They use make_harmonics / harmonic_value (copies below, so that vehicle/ does not depend on
# sound_source/).

def follower_speed_factory(rng, base_speed):
    """Return a function speed(t) with ±20 % harmonic variation.

    The follower also loses speed during sharp manoeuvres — this is applied
    separately in the simulation loop via `maneuver_speed_factor`.
    """
    h = make_harmonics(rng)
    def speed_at(t):
        return base_speed * (1.0 + 0.20 * harmonic_value(h, t))
    return speed_at


def maneuver_speed_factor(prev_direction, new_direction):
    """Speed penalty for aerial manoeuvres based on turn sharpness.

    Returns a multiplier in [0.5, 1.0]:
      - Straight flight (cos θ ≈ 1)  → factor ≈ 1.0
      - 90° turn  (cos θ ≈ 0)        → factor ≈ 0.75
      - 180° reversal (cos θ ≈ −1)   → factor ≈ 0.50
    """
    n_prev = np.linalg.norm(prev_direction)
    n_new = np.linalg.norm(new_direction)
    if n_prev < 1e-12 or n_new < 1e-12:
        return 1.0
    cos_theta = np.dot(prev_direction, new_direction) / (n_prev * n_new)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    # Linear map: cos=1 → 1.0, cos=−1 → 0.5
    return 0.75 + 0.25 * cos_theta


# ═══════════════════════════════════════════════════════════════════════════
# Harmonic helpers: copies of acoustic_tracking/sound_source/trajectory.py make_harmonics /
# harmonic_value. Same bodies, same defaults, same rng draw order (9 uniform draws for n=3):
# bitwise-equal output, checked by tests/vehicle/test_simulated_autopilot.py.
# ═══════════════════════════════════════════════════════════════════════════


def make_harmonics(rng, n=3, amp_range=(0.3, 0.8),
                   freq_range=(0.01, 0.05), phase_range=(0, 2 * np.pi)):
    """Generate random sinusoidal harmonics (amplitude, freq, phase)."""
    return [
        (rng.uniform(*amp_range), rng.uniform(*freq_range), rng.uniform(*phase_range))
        for _ in range(n)
    ]


def harmonic_value(harmonics, t):
    """Evaluate normalised sum-of-sinusoids at time *t* (output in [-1, 1])."""
    raw = sum(a * np.sin(2 * np.pi * f * t + p) for a, f, p in harmonics)
    norm = sum(a for a, _, _ in harmonics)
    return raw / norm
