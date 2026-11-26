"""Onboard EKF re-seed from the GS track after a gap without accepted updates."""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest


def _run(**kw):
    from acoustic_tracking.environment.terrain import load_terrain
    from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature
    from terrain_uav_poc.simulation import SimConfig, run_scenario, scenario_half_size, setup_scenario
    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=50.0,
                    engine_signature=PistonEngineSignature(source_lw_db=130.0), **kw)
    with contextlib.redirect_stdout(io.StringIO()):
        terrain = load_terrain(half_size_m=scenario_half_size(cfg))
        r = run_scenario(terrain, cfg, setup_scenario(terrain, cfg, rng_seed=5))
    return cfg, np.asarray(r.ekf_err_log, float)


@pytest.mark.slow
def test_coasting_ekf_is_reset_instead_of_diverging() -> None:
    """Seed 5 at 130 dB: EKF starts at ~38 s, then coasts in GS hand-off. Without the re-seed
    rule the error grows while coasting (589 m by 50 s; km later, b9_ekf.md), so the first assertion fails on the old
    code; with it the state is dropped after 3 s."""
    cfg, err = _run()
    tracked = np.isfinite(err) & (err > 0)
    assert tracked.any()
    assert err[tracked].max() < 300.0                     # rule off: 589 m at 50 s; on: 186 m
    assert tracked.sum() <= int(round((cfg.ekf_reseed_gap_s + 1.0) / cfg.dt)) * 3   # no long coasting
