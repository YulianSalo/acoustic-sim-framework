"""Ground-station tracker: fuse azimuth bearings from a ground-station network over time.

2-D estimator (no ground truth): state x = [px, py, vx, vy] (m, m/s,
local ENU), constant-velocity motion with white-acceleration noise. Each ground station
gives one azimuth (rad, ``atan2(dy, dx)`` from the station to the source) with a
standard deviation (rad). All bearings of one cycle are applied as sequential scalar
EKF updates, each gated with a chi-square(1) test (99.9 %) on the wrapped innovation.

Start: weighted least-squares intersection of the first cycle with >= 2 usable bearings
(no prior position needed). Reset: when no bearing is accepted for ``lost_after_s``.

The tracker estimates the horizontal position only: ground-station bearings are
azimuth-only. It does not command anything; ``run_scenario`` only logs it.

Sound travel time: with ``sound_speed`` set, a bearing taken at t points
to the emission-time position q = p − v·τ, τ = ρ(q)/c, ρ = √(|q − s|² + h²) (h = assumed
source height above the stations, ``source_height_m``: the 2-D state cannot observe it).
τ is solved by fixed-point iteration on the predicted state; the Jacobian includes dτ/dx:
dq = A⁻¹(dp − τ·dv), A = I + v·uᵀ/c, u = (q − s)/ρ. ``sound_speed`` None = the bearing
points to the current position (no delay).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from acoustic_tracking.interfaces.conventions import wrap_to_pi

CHI2_1_999 = 10.827566                   # chi-square(1 dof), 99.9 % gate


@dataclass(frozen=True)
class StationBearing:
    """One azimuth measurement: station position (x, y) (m), azimuth (rad), std (rad)."""
    station_xy: tuple[float, float]
    azimuth: float
    sigma: float


class GroundStationTracker:
    """2-D constant-velocity EKF over ground-station azimuth bearings.

    Parameters
    ----------
    sigma_accel : float
        White-acceleration noise std (m/s²) of the constant-velocity model. Default 10:
        tuned on 9 seeds at L_W 111 dB with the turn-limited source path (bank ≤ 30°,
        lateral accel ≤ 5.7 m/s², 39-42 m/s): 8-12 m/s² gave error median ~35 m and
        NEES mean 2.1-2.4; ≤ 3 m/s² diverged.
    init_vel_std : float
        Velocity std (m/s) at track start (velocity starts at 0).
    init_pos_floor : float
        Lower bound (m) on the start position std.
    max_sigma : float
        Bearings with std >= this (rad) carry no information (e.g. the 45° no-information
        cap of ``doa_sigma_crb``) and are ignored.
    gate : float
        Chi-square(1) gate on the normalised innovation squared, 99.9 %: with the
        delay model a 99 % gate rejected the one station that separates position from
        velocity (stations with similar delay τ see only q = p − v·τ) and diverged on 3 of
        100 straight-line Monte Carlo runs (NEES 12); 99.9 %: 0 / 100, NEES 2.0
        (tests/fusion/test_gs_tracking_delay.py).
    lost_after_s : float
        Reset the track when no bearing was accepted for this long (s).
    min_range : float
        Bearings whose predicted range is below this (m) are skipped (singular geometry).
    sound_speed : float or None
        Sound speed (m/s) for the retarded-time measurement model; None = no travel time.
    source_height_m : float
        Assumed source height above the stations (m), for the 3-D range in τ.
    retard_accel : float
        Manoeuvre acceleration (m/s²) not followed by the constant-velocity back-extrapolation
        over τ: adds (½·a·τ²)² per axis to the bearing variance. ``run_scenario``: g·tan(bank
        limit) = 5.7 m/s² (30°). Without it the turns (≈ 70 m over τ = 5 s) are outside the
        covariance: NEES ≈ 15 (no gate) or km divergence (gate); with it NEES ≈ 1.6.
    """

    def __init__(self, *, sigma_accel: float = 10.0, init_vel_std: float = 60.0,
                 init_pos_floor: float = 100.0, max_sigma: float = np.radians(44.0),
                 gate: float = CHI2_1_999, lost_after_s: float = 10.0,
                 min_range: float = 10.0, sound_speed: float | None = None,
                 source_height_m: float = 0.0, retard_accel: float = 0.0) -> None:
        self.sigma_accel = float(sigma_accel)
        self.init_vel_std = float(init_vel_std)
        self.init_pos_floor = float(init_pos_floor)
        self.max_sigma = float(max_sigma)
        self.gate = float(gate)
        self.lost_after_s = float(lost_after_s)
        self.min_range = float(min_range)
        self.sound_speed = None if sound_speed is None else float(sound_speed)
        self.source_height_m = float(source_height_m)
        self.retard_accel = float(retard_accel)
        self.reset()

    # ── state ────────────────────────────────────────────────────

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._P: np.ndarray | None = None
        self._t: float | None = None
        self._t_accept: float | None = None
        self.n_accepted = 0
        self.n_rejected = 0

    @property
    def is_initialised(self) -> bool:
        return self._x is not None

    @property
    def state(self) -> np.ndarray:
        """[px, py, vx, vy]; NaN before start."""
        return np.full(4, np.nan) if self._x is None else self._x.copy()

    @property
    def covariance(self) -> np.ndarray:
        """4 x 4 state covariance; NaN before start."""
        return np.full((4, 4), np.nan) if self._P is None else self._P.copy()

    def position_at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Predicted position (2,) and its 2 x 2 covariance at time *t*, without changing the state."""
        if self._x is None:
            return np.full(2, np.nan), np.full((2, 2), np.nan)
        x, P = self._predicted(t)
        return x[:2].copy(), P[:2, :2].copy()

    def state_at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Predicted state [px, py, vx, vy] (4,) and its 4 x 4 covariance at time *t*, without
        changing the state; NaN before start. Used to start the onboard EKF from the ground-station track."""
        if self._x is None:
            return np.full(4, np.nan), np.full((4, 4), np.nan)
        x, P = self._predicted(t)
        return x.copy(), P.copy()

    # ── filter ───────────────────────────────────────────────────

    def _predicted(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        dt = max(float(t) - float(self._t), 0.0)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.sigma_accel ** 2
        g = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * q
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = g
        Q[np.ix_([1, 3], [1, 3])] = g
        return F @ self._x, F @ self._P @ F.T + Q

    def _usable(self, obs: list[StationBearing]) -> list[StationBearing]:
        return [o for o in obs
                if np.isfinite(o.azimuth) and np.isfinite(o.sigma) and 0.0 < o.sigma < self.max_sigma]

    def _start(self, t: float, obs: list[StationBearing]) -> bool:
        """Weighted LS intersection of >= 2 bearings: n_i · p = n_i · s_i, n_i ⟂ bearing."""
        if len(obs) < 2:
            return False
        A = np.array([[-np.sin(o.azimuth), np.cos(o.azimuth)] for o in obs])
        b = np.array([A[i] @ np.asarray(o.station_xy, float) for i, o in enumerate(obs)])
        w = np.array([1.0 / o.sigma for o in obs])
        Aw, bw = A * w[:, None], b * w
        if np.linalg.cond(Aw) > 1e8:
            return False                                     # (near-)parallel bearings
        p, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
        # Start std from the bearing spread at the estimated ranges (angle std x range).
        ranges = [np.linalg.norm(p - np.asarray(o.station_xy, float)) for o in obs]
        pos_std = max(self.init_pos_floor,
                      float(np.median([o.sigma * r for o, r in zip(obs, ranges)])) * 2.0)
        self._x = np.array([p[0], p[1], 0.0, 0.0])
        self._P = np.diag([pos_std ** 2, pos_std ** 2,
                           self.init_vel_std ** 2, self.init_vel_std ** 2])
        self._t = self._t_accept = float(t)
        return True

    def _bearing_model(self, s: np.ndarray) -> tuple[float, np.ndarray, float] | None:
        """(predicted azimuth, H (4,), extra azimuth variance) of the current state for
        station s; None if the range is below ``min_range``. Extra variance: the constant-
        velocity back-extrapolation over τ misses manoeuvres, (½·a·τ²)² per axis
        (``retard_accel`` = a), mapped through |∂az/∂q|²."""
        p, v = self._x[:2], self._x[2:]
        if self.sound_speed is None:
            q, tau = p, 0.0
        else:
            c, h2 = self.sound_speed, self.source_height_m ** 2
            tau = float(np.sqrt(np.sum((p - s) ** 2) + h2)) / c
            for _ in range(20):                               # contraction, factor ≤ |v|/c
                tau_new = float(np.sqrt(np.sum((p - v * tau - s) ** 2) + h2)) / c
                if abs(tau_new - tau) < 1e-9:
                    tau = tau_new
                    break
                tau = tau_new
            q = p - v * tau
        d = q - s
        r2 = float(d @ d)
        if r2 < self.min_range ** 2:
            return None
        g = np.array([-d[1] / r2, d[0] / r2])                 # d azimuth / d q
        if self.sound_speed is None:
            gq = g
        else:
            rho = float(np.sqrt(r2 + self.source_height_m ** 2))
            A = np.eye(2) + np.outer(v, d / rho) / self.sound_speed
            gq = np.linalg.solve(A.T, g)                      # g · A⁻¹
        H = np.concatenate([gq, -tau * gq])
        extra = float(g @ g) * (0.5 * self.retard_accel * tau * tau) ** 2
        return float(np.arctan2(d[1], d[0])), H, extra

    def update(self, t: float, obs: list[StationBearing]) -> int:
        """Apply one cycle of bearings taken at time *t*. Returns the number accepted."""
        usable = self._usable(obs)
        if self._x is not None and self._t_accept is not None \
                and float(t) - self._t_accept > self.lost_after_s:
            self.reset()
        if self._x is None:
            return len(usable) if self._start(t, usable) else 0
        self._x, self._P = self._predicted(t)
        self._t = float(t)
        accepted = 0
        for o in usable:
            model = self._bearing_model(np.asarray(o.station_xy, dtype=float))
            if model is None:
                continue
            az_pred, H, extra = model
            r_var = o.sigma ** 2 + extra
            nu = float(wrap_to_pi(o.azimuth - az_pred))
            S = float(H @ self._P @ H) + r_var
            if nu * nu / S > self.gate:
                self.n_rejected += 1
                continue
            K = (self._P @ H) / S
            self._x = self._x + K * nu
            IKH = np.eye(4) - np.outer(K, H)
            self._P = IKH @ self._P @ IKH.T + np.outer(K, K) * r_var   # Joseph form
            accepted += 1
        if accepted:
            self._t_accept = float(t)
            self.n_accepted += accepted
        return accepted
