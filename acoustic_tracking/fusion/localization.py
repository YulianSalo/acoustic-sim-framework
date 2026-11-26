"""Ground-station snapshot fix: RANSAC bearing triangulation + Nelder-Mead refinement (no ground truth).

Solver of ``terrain_uav_poc.ground_stations.triangulate_from_stations``: inverse-variance
weights, ``angle_diff``, ``wls_estimate``, exhaustive-pair RANSAC (10 deg), all-station
fallback, origin fallback, bearing cost, Nelder-Mead (``maxiter`` 50, ``xatol`` 1.0), clamp
on the given bounds. The simulation-side collector (station loop, error against the true
position) is in terrain_uav_poc/ground_stations.py.

Contract: ``triangulate_bearings(valid_gs, bearings, snrs, dbs, *, x_min, x_max, y_min, y_max)``
-> ``(est_xy, inliers)``. ``valid_gs[i]``: station position (x, y used); ``bearings``: ENU azimuth
(rad, wrapped or raw); ``snrs``: dB, weight ``(10 ** (max(snr, 0) / 20)) ** 2``; ``dbs``: received
level (dB re 1e-12 W/m^2), kept for the API but unused (bearing-only cost); bounds in
m. ``est_xy``: float64 (2,), clamped; ``inliers``: station indices of the bearing cost. Draws nothing. Fewer than 2
stations -> ``ValueError``.

Notes: origin start
``[0, 0]`` when the inlier WLS fails (only with non-finite inputs); ``angle_diff`` is bitwise
``wrap_to_pi(a - b)``.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def triangulate_bearings(valid_gs, bearings, snrs, dbs, *, x_min, x_max, y_min, y_max):
    """Weighted RANSAC triangulation of bearing lines + Nelder-Mead refinement.

    Returns ``(est_xy, inliers)``: ``est_xy`` float64 (2,) clamped to the bounds, ``inliers`` the
    station indices of the bearing cost. Raises ``ValueError`` for fewer than 2 stations.
    """
    if len(valid_gs) < 2:
        raise ValueError(f"need at least 2 stations, got {len(valid_gs)}")
    weights = []
    for snr in snrs:
        # Inverse-variance weight: w ∝ 1/σ² ∝ SNR_linear²
        # Statistically optimal WLS — poor bearings contribute little.
        snr_lin = 10.0 ** (max(snr, 0.0) / 20.0)
        weights.append(snr_lin ** 2)

    # Helper: Angle difference in [-pi, pi]
    def angle_diff(a, b):
        return (a - b + np.pi) % (2 * np.pi) - np.pi

    # Helper: standard WLS on a subset of indices
    def wls_estimate(indices):
        A, b = [], []
        for i in indices:
            nx = -np.sin(bearings[i])
            ny = np.cos(bearings[i])
            w = np.sqrt(weights[i])
            A.append([w * nx, w * ny])
            b.append(w * (nx * valid_gs[i][0] + ny * valid_gs[i][1]))
        try:
            est, _, _, _ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
            return est
        except np.linalg.LinAlgError:
            return None

    # RANSAC-style outlier rejection:
    # 1. Test all pairs of stations to find a candidate intersection.
    # 2. Count how many stations "agree" (angular residual < threshold).
    # 3. Select the subset with the most inliers (highest total weight).
    best_inliers = []
    best_inlier_weight = -1.0
    threshold_rad = np.radians(10.0)  # 10 degrees tolerance

    n_stations = len(valid_gs)
    for i in range(n_stations):
        for j in range(i + 1, n_stations):
            # Compute pair intersection (unweighted)
            est_pair = wls_estimate([i, j])
            if est_pair is None:
                continue

            # Find inliers for this candidate point
            inliers = []
            weight_sum = 0.0
            for k in range(n_stations):
                gs = valid_gs[k]
                expected_az = np.arctan2(est_pair[1] - gs[1], est_pair[0] - gs[0])
                residual = abs(angle_diff(bearings[k], expected_az))
                
                if residual < threshold_rad:
                    inliers.append(k)
                    weight_sum += weights[k]
            
            if weight_sum > best_inlier_weight:
                best_inlier_weight = weight_sum
                best_inliers = inliers

    # If no consensus found (e.g. all stations diverge), fallback to using all
    if len(best_inliers) < 2:
        best_inliers = list(range(n_stations))

    # Final estimate using only the inliers
    base_est_xy = wls_estimate(best_inliers)
    if base_est_xy is None:
        base_est_xy = np.array([0.0, 0.0])

    # Bearing-only refinement (weighted angular least squares over the inliers).
    # No received-level (RSS) term: it would pull the estimate toward the loudest station
    # (~1.3 km bias in a probe; snapshot error 191 m vs 18 m for the bearings-only
    # GroundStationTracker, source 150-250 m AGL). ``dbs`` is not used.
    def joint_cost(xy):
        cost = 0.0
        for idx in best_inliers:
            gs = valid_gs[idx]
            pred_az = np.arctan2(xy[1] - gs[1], xy[0] - gs[0])
            res_az = angle_diff(bearings[idx], pred_az)
            cost += weights[idx] * (res_az ** 2)
        return cost

    # Run numerical optimization starting from the RANSAC bearing estimate
    res = minimize(joint_cost, base_est_xy, method='Nelder-Mead', 
                   options={'maxiter': 50, 'xatol': 1.0})
    est_xy = res.x

    # Clamp to terrain bounds — prevents divergence when bearing lines are nearly parallel
    est_xy[0] = float(np.clip(est_xy[0], x_min, x_max))
    est_xy[1] = float(np.clip(est_xy[1], y_min, y_max))
    return est_xy, best_inliers
