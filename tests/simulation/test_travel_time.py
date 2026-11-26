"""Sound travel time: emission-time source state for every receiver."""
from __future__ import annotations

import numpy as np
import pytest

from acoustic_tracking.environment.atmosphere import SOUND_SPEED, AtmosphericProfile
from acoustic_tracking.environment.propagation import emission_time
from terrain_uav_poc import ground_stations
from terrain_uav_poc.simulation import emission_state, path_with_history

C = SOUND_SPEED


def line_path(v, p0=(0.0, 0.0, 200.0)):
    """Straight path along +x at speed v (m/s)."""
    p0 = np.asarray(p0, dtype=float)
    return lambda t: p0 + np.array([v * t, 0.0, 0.0])


def test_static_source_delay_is_range_over_c():
    rcv = np.array([1500.0, 2000.0, 200.0])              # 2500 m from the source
    assert emission_time(line_path(0.0), 10.0, rcv) == pytest.approx(10.0 - 2500.0 / C, abs=1e-9)


@pytest.mark.parametrize("v", (40.0, 120.0))
def test_receding_source_closed_form(v):
    """Receiver at x = -D behind a source moving away: t_e = (t - D/c) / (1 + v/c)."""
    d, t_rx = 2000.0, 30.0
    rcv = np.array([-d, 0.0, 200.0])
    expected = (t_rx - d / C) / (1.0 + v / C)
    assert emission_time(line_path(v), t_rx, rcv) == pytest.approx(expected, abs=1e-6)


def test_path_with_history_extrapolates_before_zero():
    f = line_path(40.0)
    clamped = lambda t: f(max(t, 0.0))                   # noqa: E731  like build_turn_limited_path
    src_at = path_with_history(clamped, 0.2)
    np.testing.assert_allclose(src_at(-5.0), f(-5.0), atol=1e-9)
    np.testing.assert_array_equal(src_at(3.0), f(3.0))


def test_emission_state_velocity_and_sound_speed():
    src_at = line_path(40.0)
    rcv = np.array([0.0, 1000.0, 200.0])
    t_e, p, v = emission_state(src_at, 20.0, rcv, None, 0.2)
    assert np.linalg.norm(p - rcv) == pytest.approx(C * (20.0 - t_e), abs=1e-3)   # tol_s 1e-6 s = 0.3 mm
    np.testing.assert_allclose(v, [40.0, 0.0, 0.0], atol=1e-9)
    atmo = AtmosphericProfile()
    t_a, p_a, _ = emission_state(src_at, 20.0, rcv, atmo, 0.2)
    c_t = float(atmo.sound_speed(200.0))
    assert np.linalg.norm(p_a - rcv) == pytest.approx(c_t * (20.0 - t_a), abs=1e-3)


def test_stations_measure_their_own_emission_state(monkeypatch):
    calls = []

    def fake(terrain, rng, source_pos, gs, **kw):
        calls.append((np.asarray(source_pos).copy(), kw["source_vel"], kw["spectral_lines"]))
        d = np.asarray(source_pos)[:2] - np.asarray(gs)[:2]
        return float(np.arctan2(d[1], d[0])), 60.0, 20.0

    class Terrain:
        x_min, x_max, y_min, y_max = -5000.0, 5000.0, -5000.0, 5000.0

    monkeypatch.setattr(ground_stations, "station_doa_2d", fake)
    stations = [np.array([-1000.0, 0.0, 5.0]), np.array([0.0, -1000.0, 5.0]), np.array([1000.0, 800.0, 5.0])]
    lagged = np.array([-100.0, 0.0, 200.0])               # every station hears the same old position
    emission = [(lagged, np.array([40.0, 0.0, 0.0]), [(400.0 + i, 1.0)]) for i in range(3)]
    now = np.array([0.0, 0.0, 200.0])
    est, err = ground_stations.triangulate_from_stations(Terrain(), None, now, stations, emission=emission)
    assert [c[2] for c in calls] == [e[2] for e in emission]
    for c, e in zip(calls, emission):
        np.testing.assert_array_equal(c[0], e[0])
    np.testing.assert_allclose(est, lagged[:2], atol=1e-6)    # fix = emission-time position
    assert err == pytest.approx(100.0, abs=1e-6)              # error against the current position
