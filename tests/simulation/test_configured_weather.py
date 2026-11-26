"""run_scenario keeps the configured atmosphere without an OWM key."""
from __future__ import annotations

import contextlib
import io
import math


def test_configured_wind_survives_the_weather_refresh() -> None:
    from acoustic_tracking.environment.terrain import load_terrain
    from terrain_uav_poc.simulation import SimConfig, run_scenario, scenario_half_size, setup_scenario
    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=2.0, wind_speed_ref=11.0,
                    wind_dir_deg=90.0, humidity_sea_level=35.0, turbulence_Cn2=3e-13)
    with contextlib.redirect_stdout(io.StringIO()):
        terrain = load_terrain(half_size_m=scenario_half_size(cfg))
        scenario = setup_scenario(terrain, cfg, rng_seed=2)
        run_scenario(terrain, cfg, scenario)       # refresh fires at t = 0
    a = scenario["atmo"]
    assert (a.wind_speed_ref, a.h_r0, a.Cn2) == (11.0, 35.0, 3e-13)
    assert a.wind_dir_rad == math.radians(90.0)
