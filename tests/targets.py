"""Shared access layer between the test suite and the package under test.

Most test modules reach the implementation through the names exported here
(``from tests import targets as t``), so a renamed function needs one edit here
instead of one per test file.
"""
from __future__ import annotations

import dataclasses
import types
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from acoustic_tracking.vehicle.follower import simulated_autopilot as _ap
from terrain_uav_poc import ground_stations as _gs
from terrain_uav_poc import simulation as _sim

from acoustic_tracking.environment import atmosphere as _atmosphere
from acoustic_tracking.environment import propagation as _propagation
from acoustic_tracking.environment import terrain as _terrain
from acoustic_tracking.environment import weather as _weather
from acoustic_tracking.fusion import guidance as _guidance
from acoustic_tracking.fusion import localization as _localization
from acoustic_tracking.fusion import tracking as _tracking
from acoustic_tracking.interfaces import conventions
from acoustic_tracking.sensing import detection as _detection
from acoustic_tracking.sensing import mic_array as _sensing_mic
from acoustic_tracking.sensing import simulated_sensor as _simulated_sensor
from acoustic_tracking.sound_source import trajectory as _trajectory
from acoustic_tracking.sound_source.models import piston_fixed_wing as _pfw

# Type aliases for annotations in tests.
Terrain = _terrain.TerrainModel
Atmo = _atmosphere.AtmosphericProfile
Sig = _pfw.EngineSignature
Ekf = _tracking.BearingOnlyEKF


# ── terrain (environment/terrain.py) ──────────────────────────


def make_terrain(x_m: np.ndarray, y_m: np.ndarray, elev: np.ndarray) -> Terrain:
    """Build a TerrainModel from a regular grid (same interpolator as ``load_terrain``)."""
    interp = RegularGridInterpolator(
        (y_m, x_m), elev, method="linear",
        bounds_error=False, fill_value=None,
    )
    return _terrain.TerrainModel(x_m, y_m, elev, interp)


def terrain_z(terrain: Terrain, x: float, y: float) -> float:
    """TerrainModel.terrain_z."""
    return terrain.terrain_z(x, y)


check_los = _terrain.check_los

# ── propagation (environment/propagation.py) ──────────────────

calculate_3d_intensity = _propagation.calculate_3d_intensity
doppler_shift_ratio = _propagation.doppler_shift_ratio
source_directivity_db = _propagation.source_directivity_db
terrain_intensity = _propagation.terrain_intensity
multipath_pressure_factor = _propagation.multipath_pressure_factor

# ── atmosphere (environment/atmosphere.py) ────────────────────


def make_atmo(**kw: Any) -> Atmo:
    """AtmosphericProfile(**kw)."""
    return _atmosphere.AtmosphericProfile(**kw)


absorption_coefficient = _atmosphere.absorption_coefficient
path_absorption_db = _atmosphere.path_absorption_db

# ── weather (environment/weather.py) ──────────────────────────

WeatherFetcher = _weather.WeatherFetcher
pasquill_class = _weather._pasquill_class

# ── engine signature (sound_source/models/piston_fixed_wing.py) ─

_SIG_KINDS = {
    "EngineSignature": _pfw.EngineSignature,
    "PistonEngineSignature": _pfw.PistonEngineSignature,
}


def make_engine_signature(kind: str, **fields: Any) -> Sig:
    """Construct a signature of the given kind."""
    try:
        cls = _SIG_KINDS[kind]
    except KeyError:
        raise ValueError(f"unknown signature kind {kind!r}") from None
    return cls(**fields)


def spectral_lines(sig: Sig, source_speed: float) -> list[tuple[float, float]]:
    return sig.spectral_lines(source_speed)


# ── trajectory (sound_source/trajectory.py) ───────────────────

make_harmonics = _trajectory.make_harmonics
harmonic_value = _trajectory.harmonic_value
source_speed_factory = _trajectory.source_speed_factory
source_altitude_factory = _trajectory.source_altitude_factory

# ── noise model (sensing/mic_array.py, sensing/detection.py) ──

spl_to_intensity = _sensing_mic.spl_to_intensity
compute_snr_db = _detection.compute_snr_db

# ── mic array and beamformer (sensing/detection.py, sensing/simulated_sensor.py) ──

SOUND_SPEED = _sensing_mic.SOUND_SPEED
AZ_GRID = _detection._AZ_GRID
EL_GRID = _detection._EL_GRID
find_peaks = _detection._find_peaks

# ── ground stations (terrain_uav_poc/ground_stations.py, fusion/localization.py,
#    sensing/simulated_sensor.py) ──

triangulate_from_stations = _gs.triangulate_from_stations
triangulate_bearings = _localization.triangulate_bearings
estimate_doa_gs = _simulated_sensor.estimate_doa_gs
station_doa_2d = _simulated_sensor.station_doa_2d

# ── bearing-only EKF (fusion/tracking.py) ─────────────────────


def make_ekf(**kw: Any) -> Ekf:
    """BearingOnlyEKF(**kw)."""
    return _tracking.BearingOnlyEKF(**kw)


def ekf_initialise(ekf: Ekf, *args: Any, **kw: Any) -> None:
    """BearingOnlyEKF.initialise."""
    ekf.initialise(*args, **kw)


def ekf_predict(ekf: Ekf) -> None:
    """BearingOnlyEKF.predict."""
    ekf.predict()


def ekf_update(ekf: Ekf, *args: Any, **kw: Any) -> None:
    """BearingOnlyEKF.update."""
    ekf.update(*args, **kw)


def ekf_state(ekf: Ekf) -> tuple[np.ndarray, np.ndarray]:
    """Copies of the private state ``(x (6,), P (6, 6))``."""
    if ekf._x is None or ekf._P is None:
        raise ValueError("EKF is not initialised")
    return ekf._x.copy(), ekf._P.copy()


ekf_h = _tracking.BearingOnlyEKF._h
ekf_jacobian = _tracking.BearingOnlyEKF._jacobian


def ekf_position_std(ekf: Ekf) -> float:
    return ekf.position_std


def ekf_is_converged(ekf: Ekf) -> bool:
    return ekf.is_converged


# ── flight dynamics + follower speed (vehicle/follower/simulated_autopilot.py) ──

constrain_direction = _ap.constrain_direction
follower_speed_factory = _ap.follower_speed_factory
maneuver_speed_factor = _ap.maneuver_speed_factor

# ── altitude control and guidance functions (fusion/guidance.py) ──

# The SimConfig attributes read by step_altitude_control.
ALT_CFG_ATTRS: tuple[str, ...] = (
    "dt",
    "el_integral_decay",
    "el_integral_max_boost_m",
    "max_agl",
    "obs_alt_boost_m",
    "obs_alt_early_exit_min_s",
    "obs_alt_exit_confirm_steps",
    "obs_alt_exit_fall_s",
    "obs_alt_snr_gate_db",
    "obs_plateau_boost_m",
    "obs_plateau_growth_db",
    "obs_plateau_hold_s",
    "obs_plateau_window_s",
    "obs_probe_steps",
    "obs_regression_hold_s",
    "obs_regression_threshold",
    "obs_wait_s",
    "safety_agl",
)


def alt_cfg_defaults() -> dict[str, Any]:
    """Default value of each ALT_CFG_ATTRS attribute, read from SimConfig()."""
    cfg = _sim.SimConfig()
    return {a: getattr(cfg, a) for a in ALT_CFG_ATTRS}


def make_sim_config(**kw: Any) -> _sim.SimConfig:
    """``SimConfig(**kw)``; pass ``owm_api_key=`` explicitly (its default is read from the environment)."""
    return _sim.SimConfig(**kw)


def alt_cfg(**attrs: Any) -> types.SimpleNamespace:
    """Config stand-in for the altitude controller: defaults overridden by ``attrs``."""
    unknown = set(attrs) - set(ALT_CFG_ATTRS)
    if unknown:
        raise ValueError(f"unknown altitude cfg attrs: {sorted(unknown)}")
    return types.SimpleNamespace(**{**alt_cfg_defaults(), **attrs})


def make_alt_state() -> _guidance.AltitudeState:
    return _guidance.AltitudeState()


def alt_state_fields(state: _guidance.AltitudeState) -> dict[str, Any]:
    """Dataclass fields in declaration order."""
    return {f.name: getattr(state, f.name) for f in dataclasses.fields(state)}


def alt_decision_fields(dec: _guidance.AltitudeDecision) -> dict[str, Any]:
    """Dataclass fields in declaration order."""
    return {f.name: getattr(dec, f.name) for f in dataclasses.fields(dec)}


step_altitude_control = _guidance.step_altitude_control
search_direction = _guidance.search_direction
blend_direction = _guidance.blend_direction
observability_offset = _guidance.observability_offset
altitude_target = _guidance.altitude_target
OffsetState = _guidance.OffsetState
