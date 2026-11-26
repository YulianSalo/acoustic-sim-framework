"""Per-line onboard bearing gate in run_scenario."""
from __future__ import annotations

import contextlib
import io
import math

import numpy as np
import pytest


def _run(lw_db: float, max_time: float = 20.0, **kw):
    from acoustic_tracking.environment.terrain import load_terrain
    from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature
    from terrain_uav_poc.simulation import SimConfig, run_scenario, scenario_half_size, setup_scenario
    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=max_time,
                    engine_signature=PistonEngineSignature(source_lw_db=lw_db), **kw)
    with contextlib.redirect_stdout(io.StringIO()):
        terrain = load_terrain(half_size_m=scenario_half_size(cfg))
        r = run_scenario(terrain, cfg, setup_scenario(terrain, cfg, rng_seed=2))
    return cfg, r


@pytest.mark.parametrize("lw_db", [111.0, 140.0])
def test_sigma_is_capped_below_the_gate_and_follow_needs_the_gate(lw_db):
    cfg, r = _run(lw_db)
    cap = math.radians(45.0)
    snr_line = np.asarray(r.snr_line_log)          # N = 1 at the defaults: 10·lg N = 0
    below = snr_line < cfg.onboard_snr_gate_db
    sig, sig_el = np.asarray(r.doa_sigma_log), np.asarray(r.doa_sigma_el_log)
    assert np.all(sig[below] == cap) and np.all(sig_el[below] == cap)
    assert np.all(sig[~below] < cap)
    level = 10 * np.log10(np.maximum(np.asarray(r.int_log), 1e-30) / 1e-12)
    follow = ~below & (level >= cfg.follow_db_threshold)
    if lw_db == 140.0:
        assert follow.any()                        # the onboard beamformer now runs


@pytest.mark.parametrize("kw", [{"doa_snapshot_model": "legacy"}, {"beamformer_mode": "legacy"}],
                         ids=["snapshot_model", "beamformer_mode"])
def test_removed_options_raise(kw):
    """Only the per-line snapshot model and the Bartlett/Capon beamformers are supported."""
    with pytest.raises(ValueError):
        _run(111.0, max_time=1.0, **kw)
