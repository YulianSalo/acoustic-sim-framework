"""
Multi-station triangulation: ground-station sensing loop and snapshot fix.

One ``station_doa_2d`` call per station (shared rng, fixed draw order), then the solver
``acoustic_tracking.fusion.localization.triangulate_bearings``; the returned error is
against the true position (evaluation only). Every sensed station is used; with fewer
than 2 stations the fix is NaN (error inf) and the caller keeps its last valid fix.
"""

import numpy as np
from acoustic_tracking.fusion.localization import triangulate_bearings
from acoustic_tracking.sensing.simulated_sensor import station_doa_2d


def triangulate_from_stations(terrain, rng, source_pos, stations,
                               atmo=None, source_vel=None, wind_speed=5.0,
                               source_strength=0.01, spectral_lines=None,
                               gs_windscreen_db=15.0, source_power_w=None,
                               return_obs=False, emission=None):
    """Triangulate source XY from ground-station DOA bearings.

    Uses weighted least-squares intersection of bearing lines.
    Returns (estimated_xy, position_error_m).

    Parameters
    ----------
    spectral_lines : list of (freq_Hz, weight) or None
        Forwarded to each station_doa_2d call.
    gs_windscreen_db : float
        Wind-noise reduction from GS windscreens. Forwarded to station_doa_2d.
    source_power_w : float or None
        Source acoustic power (W). Forwarded to station_doa_2d (None = source_strength).
    emission : list of (position, velocity, spectral_lines) or None
        Per station, the source state at that station's emission time (sound travel time);
        it replaces ``source_pos``, ``source_vel`` and ``spectral_lines``
        for the measurement. ``source_pos`` stays the truth for the returned error. None =
        all stations hear the current state (no travel time).
    return_obs : bool
        Also return the per-station measurements ``[(station_xy, azimuth, sigma), ...]``
        for every station (no ground truth used; same rng draws).
        Then the return value is (estimated_xy, position_error_m, obs).
    """
    valid_gs, bearings, snrs, dbs, obs = [], [], [], [], []
    for i, gs in enumerate(stations):
        s_pos, s_vel, s_lines = (emission[i] if emission is not None
                                 else (source_pos, source_vel, spectral_lines))
        if return_obs:
            az, db, snr, sig = station_doa_2d(
                terrain, rng, s_pos, gs,
                atmo=atmo, source_vel=s_vel, wind_speed=wind_speed,
                source_strength=source_strength, spectral_lines=s_lines,
                gs_windscreen_db=gs_windscreen_db, source_power_w=source_power_w,
                return_sigma=True,
            )
            obs.append(((float(gs[0]), float(gs[1])), float(az), float(sig)))
        else:
            az, db, snr = station_doa_2d(
                terrain, rng, s_pos, gs,
                atmo=atmo, source_vel=s_vel, wind_speed=wind_speed,
                source_strength=source_strength, spectral_lines=s_lines,
                gs_windscreen_db=gs_windscreen_db, source_power_w=source_power_w,
            )
        # Every sensed station is used (no truth-based filter; outliers: RANSAC in the solver)
        valid_gs.append(gs)
        bearings.append(az)
        dbs.append(db)
        snrs.append(snr)

    if len(valid_gs) < 2:                      # no fix: NaN, error inf (no truth fallback)
        nan_xy = np.full(2, np.nan)
        if return_obs:
            return nan_xy, float("inf"), obs
        return nan_xy, float("inf")

    est_xy, _ = triangulate_bearings(valid_gs, bearings, snrs, dbs,
                                     x_min=terrain.x_min, x_max=terrain.x_max,
                                     y_min=terrain.y_min, y_max=terrain.y_max)

    error = np.linalg.norm(est_xy - source_pos[:2])
    if return_obs:
        return est_xy, error, obs
    return est_xy, error
