"""
Bearing-Only Extended Kalman Filter for acoustic UAV target tracking.

Problem
-------
The follower UAV's beamformer outputs only a direction-of-arrival (DOA) bearing
— azimuth and elevation — with no range information.  From a moving platform,
accumulating bearings from successive positions creates sufficient geometry to
estimate the target's 3-D position and velocity.  This is the classical
Bearings-Only Tracking (BOT) problem.

State vector
------------
    x = [px, py, pz, vx, vy, vz]^T   (6×1, world frame, metres / m/s)

Process model — constant velocity + manoeuvre noise
----------------------------------------------------
    x_{k+1} = F · x_k + w_k,   w_k ~ N(0, Q)

    F = I + dt · [[0  I],       Q = σ_a² · [[dt⁴/4·I   dt³/2·I],
                   [0  0]]                   [dt³/2·I   dt²·I  ]]

    σ_a is the target acceleration std (m/s²), tuned for expected manoeuvre level.

Measurement model — azimuth + elevation
-----------------------------------------
    z_k = h(x_k, c_k) + v_k,   v_k ~ N(0, R_k)

    h(x, c) = [atan2(py−cy, px−cx),
               arcsin((pz−cz) / ||(px−cx, py−cy, pz−cz)||)]

    c_k is the *known* follower position at step k (GPS/INS).
    R_k = diag(σ_az², σ_el²) from the bearing CRB (``sensing.detection.doa_crb``).

Jacobian H(x, c) — closed form
--------------------------------
Let Δ = x[:3] − c,  r_h = ||(Δx, Δy)||,  r = ||Δ||.

    ∂az/∂px = −Δy / r_h²         ∂el/∂px = −Δx·Δz / (r²·r_h)
    ∂az/∂py =  Δx / r_h²         ∂el/∂py = −Δy·Δz / (r²·r_h)
    ∂az/∂pz =  0                  ∂el/∂pz =  r_h / r²
    ∂az/∂v  =  0                  ∂el/∂v  =  0

Initialisation
--------------
A single bearing cannot determine range.  We initialise with a range prior
r₀ (default 500 m, consistent with acoustic detection limits in Harvey &
O'Young 2018) and large position uncertainty (σ_xy=400 m, σ_z=200 m).
The filter converges as the follower manoeuvres and successive bearings provide
triangulation geometry.

Observability note
------------------
A stationary observer cannot recover range from bearing-only measurements.
The follower is always moving, so the system is observable in practice.
Convergence requires ~10–30 s at typical intercept speeds.

References
----------
Bar-Shalom, Li & Kirubarajan, "Estimation with Applications to Tracking
and Navigation", Wiley 2001, Chapter 4.
"""

from __future__ import annotations

import numpy as np

EL_GUARD_DEG = 75.0                      # |el| above which the update uses the elevation only
EL_GUARD_RAD = float(np.radians(EL_GUARD_DEG))
# Innovation gate: chi-square 99 % for 2 / 1 measurement dof. Rejects gross
# bearing errors (e.g. a wrong-sign elevation near the nadir) that the CRB sigma does not cover.
GATE_CHI2 = {2: 9.210340, 1: 6.634897}


class BearingOnlyEKF:
    """Extended Kalman Filter for bearing-only acoustic target tracking.

    Parameters
    ----------
    sigma_accel : float
        Target manoeuvre noise standard deviation (m/s²).
        Use ~2 m/s² for cruise-missile class, ~5 m/s² for agile UAV.
    dt : float
        Simulation time step (s).
    convergence_threshold : float
        Position standard deviation (m) below which the tracker is
        considered "converged" and its 3-D estimate can replace the
        raw bearing for follow phase steering.
    sound_speed : float or None
        Sound speed (m/s) for the retarded-time bearing model (as in the ground-station
        tracker): the bearing received at the follower position o points to q = p − v·τ,
        τ = |q − o|/c (3-D, fixed point). None = no travel time (bearing to p).
    retard_accel : float
        Manoeuvre acceleration (m/s²) not followed by the constant-velocity back-extrapolation
        over τ: adds (½·a·τ²)²·G·Gᵀ to R (G = ∂(az, el)/∂q).
    """

    def __init__(self,
                 sigma_accel: float = 3.0,
                 dt: float = 0.2,
                 convergence_threshold: float = 150.0,
                 min_bearing_change_deg: float = 5.0,
                 observability_window: int = 10,
                 sound_speed: float | None = None,
                 retard_accel: float = 0.0) -> None:
        self.sigma_accel = float(sigma_accel)
        self.dt = float(dt)
        self.convergence_threshold = float(convergence_threshold)
        self.min_bearing_change_rad = np.radians(min_bearing_change_deg)
        self.observability_window = observability_window
        self.sound_speed = None if sound_speed is None else float(sound_speed)
        self.retard_accel = float(retard_accel)

        # State and covariance — uninitialised until first bearing
        self._x: np.ndarray | None = None   # (6,)
        self._P: np.ndarray | None = None   # (6, 6)

        # Bearing history for observability check
        self._az_history: list[float] = []
        self.n_rejected = 0                  # updates rejected by the innovation gate
        self.n_accepted = 0                  # updates applied
        self.n_resets = 0                    # reset() calls (re-seed from the GS track)

        # Pre-build constant matrices
        dt = self.dt
        # State-transition matrix F
        self._F = np.eye(6)
        self._F[0, 3] = dt
        self._F[1, 4] = dt
        self._F[2, 5] = dt

        # Process noise Q (Singer model)
        q = float(sigma_accel ** 2)
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        # Position-position block
        Qpp = q * (dt4 / 4.0) * np.eye(3)
        # Position-velocity cross block
        Qpv = q * (dt3 / 2.0) * np.eye(3)
        # Velocity-velocity block
        Qvv = q * dt2 * np.eye(3)
        self._Q = np.block([[Qpp, Qpv],
                             [Qpv, Qvv]])

    # ─── Initialisation ───────────────────────────────────────────

    def initialise(self,
                   follower_pos: np.ndarray,
                   az_rad: float,
                   el_rad: float,
                   r_prior: float = 500.0,
                   sigma_xy: float = 400.0,
                   sigma_z: float = 200.0,
                   sigma_v: float = 50.0) -> None:
        """Initialise the filter from the first bearing measurement.

        Places the initial state estimate at range r_prior along the
        measured bearing from follower_pos, with large initial uncertainty.

        Parameters
        ----------
        follower_pos : (3,)  follower position in world frame
        az_rad, el_rad : measured azimuth and elevation (radians)
        r_prior : float  initial range estimate (m) — acoustic detection prior
        sigma_xy : float  horizontal position uncertainty (m)
        sigma_z  : float  vertical position uncertainty (m)
        sigma_v  : float  velocity uncertainty (m/s)
        """
        cos_el = np.cos(el_rad)
        d_hat = np.array([cos_el * np.cos(az_rad),
                          cos_el * np.sin(az_rad),
                          np.sin(el_rad)])

        init_pos = follower_pos + r_prior * d_hat
        init_vel = np.zeros(3)

        self._x = np.concatenate([init_pos, init_vel])

        self._P = np.diag([
            sigma_xy ** 2, sigma_xy ** 2, sigma_z ** 2,
            sigma_v ** 2,  sigma_v ** 2,  sigma_v ** 2,
        ])

    def initialise_state(self, x0: np.ndarray, P0: np.ndarray) -> None:
        """Initialise from a given state [px, py, pz, vx, vy, vz] (6,) and covariance (6 x 6),
        e.g. the ground-station track plus a height prior. A start with a small range
        uncertainty keeps the bearing-only EKF in its consistent regime."""
        x0 = np.asarray(x0, dtype=float).reshape(6)
        P0 = np.asarray(P0, dtype=float).reshape(6, 6)
        if not (np.all(np.isfinite(x0)) and np.all(np.isfinite(P0))):
            raise ValueError("initialise_state needs a finite state and covariance")
        self._x = x0.copy()
        self._P = 0.5 * (P0 + P0.T)

    @property
    def is_initialised(self) -> bool:
        return self._x is not None

    def reset(self) -> None:
        """Drop the state (uninitialised); counters are kept. The caller re-seeds the filter,
        e.g. from the ground-station track after a gap without accepted updates."""
        self._x = None
        self._P = None
        self._az_history.clear()
        self.n_resets += 1

    # ─── Predict step ─────────────────────────────────────────────

    def predict(self) -> None:
        """Propagate state and covariance forward one time step."""
        if not self.is_initialised:
            return
        self._x = self._F @ self._x
        self._P = self._F @ self._P @ self._F.T + self._Q

    # ─── Update step ──────────────────────────────────────────────

    def update(self,
               follower_pos: np.ndarray,
               az_rad: float,
               el_rad: float,
               sigma_az: float,
               sigma_el: float) -> None:
        """Incorporate a new bearing measurement.

        Parameters
        ----------
        follower_pos : (3,)  current follower position
        az_rad, el_rad : measured azimuth and elevation (radians)
        sigma_az, sigma_el : measurement standard deviations (radians)
        """
        if not self.is_initialised:
            return

        # Track bearing history for observability guard
        self._az_history.append(az_rad)
        if len(self._az_history) > self.observability_window + 1:
            self._az_history.pop(0)

        x = self._x
        P = self._P

        # Predicted measurement, Jacobian, extra variance (retarded-time model if sound_speed)
        z_pred, H, R_extra = self._measurement_model(x, follower_pos)

        # Innovation — wrap azimuth to (−π, π)
        z_meas = np.array([az_rad, el_rad])
        nu = z_meas - z_pred
        nu[0] = (nu[0] + np.pi) % (2 * np.pi) - np.pi   # wrap azimuth

        # Measurement noise covariance
        R = np.diag([sigma_az ** 2 + 1e-6, sigma_el ** 2 + 1e-6]) + R_extra

        # Near-zenith guard: above EL_GUARD the azimuth row (∝ 1/r_h²) is badly linearised
        # and the azimuth itself is ill-defined; update with the elevation only.
        if abs(float(z_pred[1])) > EL_GUARD_RAD:
            H, nu, R = H[1:2], nu[1:2], R[1:2, 1:2]

        # Kalman gain
        S = H @ P @ H.T + R
        S_inv = np.linalg.inv(S)
        if float(nu @ S_inv @ nu) > GATE_CHI2[nu.size]:      # gate: reject, keep the prediction
            self.n_rejected += 1
            return
        K = P @ H.T @ S_inv

        # State and covariance update (Joseph form for numerical stability)
        self.n_accepted += 1
        self._x = x + K @ nu
        IKH = np.eye(6) - K @ H
        self._P = IKH @ P @ IKH.T + K @ R @ K.T

    # ─── Measurement function and Jacobian ────────────────────────

    def retarded_position(self, x: np.ndarray, follower_pos: np.ndarray) -> tuple[np.ndarray, float]:
        """(q, τ): emission-time position q = p − v·τ with τ = |q − o|/c (o = follower_pos).
        Without ``sound_speed``: (p, 0). Fixed point; contraction factor ≤ |v|/c."""
        p, v = x[:3], x[3:]
        if self.sound_speed is None:
            return p.copy(), 0.0
        o = np.asarray(follower_pos, dtype=float)
        tau = float(np.linalg.norm(p - o)) / self.sound_speed
        for _ in range(30):
            tau_new = float(np.linalg.norm(p - v * tau - o)) / self.sound_speed
            if abs(tau_new - tau) < 1e-10:
                tau = tau_new
                break
            tau = tau_new
        return p - v * tau, tau

    def _measurement_model(self, x: np.ndarray, follower_pos: np.ndarray
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(z_pred (2,), H (2×6), R_extra (2×2)) at state x.

        Retarded model: z = h(q), q = p − v·τ(p, v). With d = q − o, ρ = |d|:
        dq = A⁻¹(dp − τ dv), A = I + v (d/ρ)ᵀ / c, so H = [G A⁻¹, −τ G A⁻¹], G = ∂h/∂q.
        R_extra = (½·a·τ²)²·G·Gᵀ (manoeuvre over τ). Without ``sound_speed``: the old model.
        """
        q, tau = self.retarded_position(x, follower_pos)
        xq = np.concatenate([q, x[3:]])
        z_pred = self._h(xq, follower_pos)
        G = self._jacobian(xq, follower_pos)[:, :3]
        if self.sound_speed is None:
            return z_pred, np.hstack([G, np.zeros((2, 3))]), np.zeros((2, 2))
        d = q - np.asarray(follower_pos, dtype=float)
        rho = max(float(np.linalg.norm(d)), 1e-9)
        A = np.eye(3) + np.outer(x[3:], d / rho) / self.sound_speed
        GA = np.linalg.solve(A.T, G.T).T                       # G · A⁻¹
        H = np.hstack([GA, -tau * GA])
        R_extra = (0.5 * self.retard_accel * tau * tau) ** 2 * (G @ G.T)
        return z_pred, H, R_extra

    @staticmethod
    def _h(x: np.ndarray, follower_pos: np.ndarray) -> np.ndarray:
        """Predicted measurement [azimuth, elevation] (radians)."""
        delta = x[:3] - follower_pos
        r_h = float(np.linalg.norm(delta[:2]))
        r   = float(np.linalg.norm(delta))
        if r < 1e-6:
            return np.zeros(2)
        az = np.arctan2(delta[1], delta[0])
        el = np.arcsin(np.clip(delta[2] / r, -1.0, 1.0))
        return np.array([az, el])

    @staticmethod
    def _jacobian(x: np.ndarray, follower_pos: np.ndarray) -> np.ndarray:
        """Measurement Jacobian H = ∂h/∂x  (2×6)."""
        delta = x[:3] - follower_pos           # (Δx, Δy, Δz)
        dx, dy, dz = delta
        r_h2 = dx * dx + dy * dy             # horizontal range squared
        r_h  = np.sqrt(max(r_h2, 1e-9))
        r2   = r_h2 + dz * dz               # slant range squared
        r    = np.sqrt(max(r2, 1e-9))

        # Azimuth partial derivatives w.r.t. position
        d_az_dx = -dy / max(r_h2, 1e-9)
        d_az_dy =  dx / max(r_h2, 1e-9)
        d_az_dz =  0.0

        # Elevation partial derivatives w.r.t. position: el = atan2(dz, r_h)
        #   ∂el/∂(dx, dy) = −(dx, dy)·dz / (r²·r_h),   ∂el/∂dz = r_h / r²
        # (checked against finite differences, tests/physics/test_ekf_consistency.py)
        d_el_dx = -(dx * dz) / (r2 * r_h + 1e-12)
        d_el_dy = -(dy * dz) / (r2 * r_h + 1e-12)
        d_el_dz =  r_h       / (r2 + 1e-12)

        H = np.zeros((2, 6))
        H[0, 0] = d_az_dx;  H[0, 1] = d_az_dy;  H[0, 2] = d_az_dz
        H[1, 0] = d_el_dx;  H[1, 1] = d_el_dy;  H[1, 2] = d_el_dz
        return H

    # ─── Properties ───────────────────────────────────────────────

    @property
    def position(self) -> np.ndarray:
        """Estimated target position (3,)."""
        if self._x is None:
            return np.zeros(3)
        return self._x[:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        """Estimated target velocity (3,)."""
        if self._x is None:
            return np.zeros(3)
        return self._x[3:].copy()

    @property
    def position_std(self) -> float:
        """Position uncertainty: sqrt(trace(P[:3,:3])) in metres."""
        if self._P is None:
            return float('inf')
        return float(np.sqrt(np.trace(self._P[:3, :3])))

    @property
    def _is_observable(self) -> bool:
        """True if bearing has changed enough over the history window.

        Bearing-only tracking is unobservable when the target bearing barely
        changes (head-on pursuit, constant-bearing collision course).  Requiring
        a minimum total bearing change prevents false-convergence declarations.
        """
        if len(self._az_history) < self.observability_window:
            return False
        # Total wrapped-azimuth change over window
        angles = np.array(self._az_history)
        diffs = np.diff(np.unwrap(angles))
        total_change = float(np.abs(diffs).sum())
        return total_change >= self.min_bearing_change_rad

    @property
    def is_converged(self) -> bool:
        """True when position uncertainty is below threshold AND observability is satisfied."""
        return (self.is_initialised
                and self.position_std < self.convergence_threshold
                and self._is_observable)

    def state_summary(self) -> str:
        """Short human-readable state string for logging."""
        if not self.is_initialised:
            return "EKF: uninit"
        pos = self.position
        return (f"EKF: pos=({pos[0]:.0f},{pos[1]:.0f},{pos[2]:.0f})m "
                f"std={self.position_std:.0f}m "
                f"{'CONV' if self.is_converged else 'conv...'}")
