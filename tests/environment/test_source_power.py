"""Source sound power level L_W -> per-line monopole strength -> received intensity."""
from __future__ import annotations

import math

import numpy as np
import pytest

from acoustic_tracking.environment.propagation import (lw_to_power,
                                                       monopole_strength_for_power)
from tests import targets as t


def test_lw_to_power():
    assert lw_to_power(120.0) == pytest.approx(1.0, rel=1e-12)
    assert lw_to_power(111.0) == pytest.approx(10 ** -0.9, rel=1e-12)   # ~0.126 W


@pytest.mark.parametrize("freq", [100.0, 380.0, 760.0, 1500.0])
def test_monopole_strength_radiates_power(freq):
    """Free-field intensity of q from monopole_strength_for_power is W / (4 pi r^2) at any r, f."""
    w0 = 0.126
    q = monopole_strength_for_power(w0, freq)
    for r in (50.0, 500.0, 4000.0):
        i_vec, _ = t.calculate_3d_intensity(freq, np.zeros(3), np.array([r, 0.0, 0.0]),
                                            source_strength=q)
        assert float(np.linalg.norm(i_vec)) == pytest.approx(w0 / (4 * math.pi * r * r), rel=1e-9)


def _flat():
    x = np.linspace(-3000.0, 3000.0, 13)
    return t.make_terrain(x, x.copy(), np.zeros((13, 13)))


def test_terrain_intensity_power_mode_matches_spreading_and_ignores_q():
    terr = _flat()
    src, obs = np.array([0.0, 0.0, 300.0]), np.array([1200.0, 900.0, 300.0])
    r = float(np.linalg.norm(obs - src))
    lines = [(380.0, 0.5), (760.0, 0.3), (1140.0, 0.2)]
    w0 = lw_to_power(111.0)
    a = t.terrain_intensity(terr, src, obs, spectral_lines=lines, source_power_w=w0,
                            source_strength=2.0)
    b = t.terrain_intensity(terr, src, obs, spectral_lines=lines, source_power_w=w0,
                            source_strength=0.01)
    assert a == b == pytest.approx(w0 / (4 * math.pi * r * r), rel=1e-9)


def test_terrain_intensity_default_is_unchanged():
    terr = _flat()
    src, obs = np.array([0.0, 0.0, 300.0]), np.array([1200.0, 900.0, 300.0])
    a = t.terrain_intensity(terr, src, obs, source_strength=0.02)
    b = t.terrain_intensity(terr, src, obs, source_strength=0.02, source_power_w=None)
    assert a == b


def test_source_level_belongs_to_the_engine_model():
    """L_W is a parameter of the 2-stroke ICE signature, not a global default."""
    from acoustic_tracking.sound_source.models.piston_fixed_wing import (
        PFW_LW_DB, EngineSignature, PistonEngineSignature)
    assert PistonEngineSignature().source_lw_db == PFW_LW_DB == 111.0
    assert EngineSignature().source_lw_db is None          # generic engine: unspecified
    assert PistonEngineSignature(source_lw_db=105.0).source_lw_db == 105.0


def test_rendezvous_level_follows_the_engine_level():
    from acoustic_tracking.sound_source.models.piston_fixed_wing import (EngineSignature,
                                                                         PistonEngineSignature)
    from terrain_uav_poc.simulation import SimConfig, rendezvous_level_db
    cfg = SimConfig(owm_api_key="")                         # 111 dB, radius 100 m
    assert rendezvous_level_db(cfg) == pytest.approx(111.0 - 10 * math.log10(4 * math.pi * 1e4))
    cfg = SimConfig(owm_api_key="", engine_signature=PistonEngineSignature(source_lw_db=121.0))
    assert rendezvous_level_db(cfg) == pytest.approx(121.0 - 10 * math.log10(4 * math.pi * 1e4))
    assert rendezvous_level_db(SimConfig(owm_api_key="", engine_signature=EngineSignature())) == 110.0
    assert rendezvous_level_db(SimConfig(owm_api_key="", rendezvous_db=70.0)) == 70.0
