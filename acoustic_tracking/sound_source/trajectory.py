"""Scripted source motion: speed/altitude factories (sums of sinusoids) and a turn-limited path.

The follower (tracking UAV) has its own copies of the harmonic helpers in
vehicle/follower/simulated_autopilot.py.
"""
from __future__ import annotations
import numpy as np
from scipy.interpolate import CubicSpline


# ── Harmonic oscillation helpers ───────────────────────────────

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


def source_speed_factory(rng, base_speed, variation: float = 0.20):
    """Return a function speed(t) = base * (1 ± variation) (default ±20 %)."""
    h = make_harmonics(rng)
    def speed_at(t):
        return base_speed * (1.0 + variation * harmonic_value(h, t))
    return speed_at


def source_altitude_factory(rng, base_agl, max_climb_rate: float = 6.0,
                             dt_build: float = 0.1):
    """Return a function agl(t) realistic for a fixed-wing UAV.

    Design choices
    --------------
    - Target AGL varies ±20 % around base_agl with slow sinusoids
      (freq 0.002–0.008 Hz → periods 125–500 s, i.e. 8–35 km at 70 m/s).
    - Actual AGL is rate-limited to *max_climb_rate* (default 5 m/s),
      producing the gradual climbs and descents of a real fixed-wing.
    - Hard floor of 50 m AGL.
    """
    h = make_harmonics(rng, freq_range=(0.002, 0.008))

    # Pre-integrate the rate-limited trajectory on a fine grid so pos_func
    # can do a simple table lookup without re-running the integrator.
    T_MAX = 3600.0   # 1 hour — more than any scenario needs
    ts = np.arange(0.0, T_MAX + dt_build, dt_build)
    agl_table = np.empty(len(ts))
    agl_table[0] = base_agl
    for i, t in enumerate(ts[1:], start=1):
        target = max(base_agl * (1.0 + 0.20 * harmonic_value(h, t)), 50.0)
        delta = target - agl_table[i - 1]
        max_delta = max_climb_rate * dt_build
        agl_table[i] = agl_table[i - 1] + np.clip(delta, -max_delta, max_delta)

    agl_spline = CubicSpline(ts, agl_table)

    def agl_at(t):
        return float(max(agl_spline(np.clip(t, 0.0, T_MAX)), 50.0))

    return agl_at


# ── Turn-limited fixed-wing path ──────────────────────────────

G_ACC = 9.80665   # m/s²


def build_turn_limited_path(terrain, waypoints, speed_func, agl_func, *, t_max: float,
                            max_bank_deg: float = 30.0, dt: float = 0.05,
                            accept_factor: float = 1.5):
    """Fixed-wing kinematic path through *waypoints*, cycled so it never ends.

    Coordinated-turn model: speed v(t) = ``speed_func(t)``, heading rate limited to
    ω_max = g·tan(bank_max) / v, so the lateral acceleration is ≤ g·tan(bank_max)
    (5.66 m/s² at 30°; turn radius 283 m at 40 m/s). The heading steers to the next
    waypoint; a waypoint counts as reached within ``accept_factor`` × turn radius, or
    is skipped after a timeout (2 × straight-line time + one full turn), so a waypoint
    inside the turn circle cannot cause endless orbiting. Waypoints are visited in a loop.

    The path is integrated on a ``dt`` grid up to ``t_max`` and interpolated with cubic
    splines in time (smooth velocity, no kinks). Starts at waypoints[0], heading to
    waypoints[1]. z = terrain + ``agl_func(t)``. Returns (pos_func, t_max).
    """
    wp = np.asarray(waypoints, dtype=float)[:, :2]
    if len(wp) < 2:
        raise ValueError("need at least 2 waypoints")
    tan_b = np.tan(np.radians(max_bank_deg))
    n = int(np.ceil(t_max / dt)) + 1
    ts = np.arange(n) * dt
    xy = np.empty((n, 2))
    xy[0] = wp[0]
    d0 = wp[1] - wp[0]
    psi = float(np.arctan2(d0[1], d0[0]))
    k = 1                                   # index of the waypoint being flown to
    t_leg = 0.0
    for i in range(1, n):
        t = ts[i - 1]
        v = max(float(speed_func(t)), 1.0)
        radius = v * v / (G_ACC * tan_b)
        d = wp[k] - xy[i - 1]
        dist = float(np.hypot(d[0], d[1]))
        leg_timeout = 2.0 * np.linalg.norm(wp[k] - wp[k - 1]) / v + 2.0 * np.pi * radius / v
        if dist < accept_factor * radius or t_leg > leg_timeout:
            k = (k + 1) % len(wp)
            t_leg = 0.0
            d = wp[k] - xy[i - 1]
        err = (np.arctan2(d[1], d[0]) - psi + np.pi) % (2 * np.pi) - np.pi
        w_max = G_ACC * tan_b / v
        psi += float(np.clip(err, -w_max * dt, w_max * dt))
        xy[i] = xy[i - 1] + v * dt * np.array([np.cos(psi), np.sin(psi)])
        t_leg += dt

    cs_x = CubicSpline(ts, xy[:, 0])
    cs_y = CubicSpline(ts, xy[:, 1])

    def pos_func(t):
        tc = float(np.clip(t, 0.0, ts[-1]))
        x = float(np.clip(cs_x(tc), terrain.x_min, terrain.x_max))
        y = float(np.clip(cs_y(tc), terrain.y_min, terrain.y_max))
        return np.array([x, y, terrain.terrain_z(x, y) + agl_func(t)])

    return pos_func, float(ts[-1])
