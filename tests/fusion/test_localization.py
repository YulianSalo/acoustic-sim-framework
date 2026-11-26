"""Ground-station snapshot fix: ``triangulate_from_stations`` and its solver ``triangulate_bearings``.

The collector ``triangulate_from_stations`` is driven with a scripted ``station_doa_2d``
(stubbed in its ``__globals__``); the solver is also called directly. Terrain: flat,
asymmetric bounds x [-3000, 2000], y [-1500, 2500] m, so x/y swaps are visible.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from tests import targets as t

DEG = math.pi / 180.0
T2 = np.array([300.0, 200.0, 250.0])                      # source, inside the bounds
ST4 = [np.array([-2500.0, -1800.0, 121.0]), np.array([1900.0, -1400.0, 122.0]),
       np.array([-200.0, 2400.0, 123.0]), np.array([1800.0, 1500.0, 124.0])]
OFF4 = (1.5 * DEG, -2.0 * DEG, 1.0 * DEG, -1.2 * DEG)     # bearing errors, all inliers
ST_T = [np.array([-1200.0, -800.0, 120.0]), np.array([1500.0, -700.0, 120.0]),   # ~1.5 km from T2
        np.array([200.0, 1700.0, 120.0]), np.array([7300.0, 2600.0, 120.0])]     # far: its pair
#        intersections lie far from T2, so a 10.1 deg error there is an outlier everywhere (9.9: inlier)
C3 = np.array([1500.0, -700.0])                           # common point of the fallback-case bearing lines
GOLD_FALLBACK = (2000.0, -1199.573852867105)      # reference estimate of the fallback case (x clamped)
PT, QT = (-1500.0, 1500.0), (1200.0, -800.0)
ST_TIE = [np.array([-2800.0, 300.0, 120.0]), np.array([-500.0, 2400.0, 120.0]),     # aim at PT
          np.array([1900.0, 600.0, 120.0]), np.array([-200.0, -1400.0, 120.0])]     # aim at QT


@pytest.fixture(scope="module")
def terrain():
    x, y = np.linspace(-3000.0, 2000.0, 11), np.linspace(-1500.0, 2500.0, 11)
    return t.make_terrain(x, y, np.full((11, 11), 120.0))


def _bearing(st, p):
    return math.atan2(p[1] - st[1], p[0] - st[0])


def _exact(stations, p, offsets=None, db=30.0, snr=20.0):
    offs = offsets or [0.0] * len(stations)
    return [(_bearing(s, p) + o, db, snr) for s, o in zip(stations, offs)]


def _collector(monkeypatch, terrain, src, stations, obs, **kw):
    """Collector run with ``station_doa_2d`` returning the scripted ``(az, db, snr)`` per call."""
    calls = []

    def fake(terrain_, rng, source_pos, gs, **kwargs):
        calls.append((terrain_, rng, source_pos, gs, kwargs))
        return obs[len(calls) - 1]

    monkeypatch.setitem(t.triangulate_from_stations.__globals__, "station_doa_2d", fake)
    rng = np.random.default_rng(0)
    est, err = t.triangulate_from_stations(terrain, rng, src, stations, **kw)
    return est, err, calls, rng


def _fallback_case():
    """S0, S1 point away from C3 (C3 behind them), S2 points at C3: every pair intersection is C3
    with one inlier (S2), so the best set has < 2 members and all stations are used."""
    sts, obs = [], []
    for ang, toward in ((90.0, False), (210.0, False), (330.0, True)):
        a = ang * DEG
        st = np.array([C3[0] + 1000.0 * math.cos(a), C3[1] + 1000.0 * math.sin(a), 120.0])
        sts.append(st)
        obs.append((a + math.pi if toward else a, 30.0, 20.0))
    return sts, obs


def _filter_case():
    """Geometry: ``s_out`` just under 10 m from the source, ``s_in`` at exactly 10 m, two far
    stations; distinct SNRs, distinct levels above 40 dB and small bearing errors, so a
    per-station SNR list that slips by one index changes the weights and the estimate.
    Levels do not enter the estimate (no RSS term)."""
    src = np.array([100.5, -200.25, 300.0])
    s_in = src + np.array([10.0, 0.0, -280.0])
    s_out = src + np.array([0.0, 10.0 - 2.0 ** -10, -280.0])
    s_far, s_far2 = np.array([-1800.0, 1400.0, 125.0]), np.array([1900.0, 1300.0, 126.0])
    ob = {"out": (_bearing(s_out, src), 70.0, 45.0), "in": (_bearing(s_in, src) + 0.02, 55.0, 0.0),
          "far": (_bearing(s_far, src) - 0.015, 62.0, 30.0), "far2": (_bearing(s_far2, src) + 0.01, 48.0, 12.0)}
    return src, s_in, s_out, s_far, s_far2, ob


def _rss_obs(top):
    return [(_bearing(s, T2) + o, top + d, 20.0) for s, o, d in zip(ST4, OFF4, (0.0, -3.0, -6.0, -1.0))]


# ── collector: triangulate_from_stations ───────────────────────


def test_collector_uses_every_station_and_has_no_truth_fallback(monkeypatch, terrain):
    """No station filter based on the true range and no fallback to the true position;
    a failed fix (< 2 stations) is NaN with error inf."""
    src, s_in, s_out, s_far, s_far2, ob = _filter_case()
    est, err, calls, _ = _collector(monkeypatch, terrain, src, [s_out, s_in], [ob["out"], ob["in"]])
    assert len(calls) == 2 and math.isfinite(err) and np.all(np.isfinite(est))   # < 10 m station used
    all4, obs4 = [s_out, s_in, s_far, s_far2], [ob["out"], ob["in"], ob["far"], ob["far2"]]
    est, err, calls, _ = _collector(monkeypatch, terrain, src, all4, obs4)
    assert len(calls) == 4 and math.isfinite(err)
    assert err == np.linalg.norm(est - src[:2])                # truth error = evaluation metric only
    without = _collector(monkeypatch, terrain, src, all4[1:], obs4[1:])[0]
    assert est.tobytes() != without.tobytes()                  # the near station enters the fix
    est, err, calls, _ = _collector(monkeypatch, terrain, src, [s_far], [ob["far"]])
    assert len(calls) == 1 and err == float("inf") and np.all(np.isnan(est))     # no fix, no truth


def test_ransac_ten_degree_threshold(monkeypatch, terrain):
    three = _collector(monkeypatch, terrain, T2, ST_T[:3], _exact(ST_T[:3], T2))[0]
    out = _collector(monkeypatch, terrain, T2, ST_T, _exact(ST_T, T2, [0.0, 0.0, 0.0, 10.1 * DEG]))[0]
    inn = _collector(monkeypatch, terrain, T2, ST_T, _exact(ST_T, T2, [0.0, 0.0, 0.0, 9.9 * DEG]))[0]
    assert np.max(np.abs(three - T2[:2])) < 2.0
    assert out.tobytes() == three.tobytes()      # 10.1 deg: outlier, not in the bearing cost (RSS off)
    assert inn.tobytes() != three.tobytes()      # 9.9 deg: inlier, it moves the estimate
    tie = [(_bearing(s, p), 30.0, 20.0) for s, p in zip(ST_TIE, (PT, PT, QT, QT))]
    est = _collector(monkeypatch, terrain, T2, ST_TIE, tie)[0]   # pairs (0,1) and (2,3) tie at 2 inliers
    assert np.max(np.abs(est - np.array(PT))) < 2.0         # strict '>': the first pair's set wins


def test_fewer_than_two_inliers_uses_all_stations(monkeypatch, terrain):
    sts, obs = _fallback_case()
    est, err, _, _ = _collector(monkeypatch, terrain, np.array([C3[0], C3[1], 300.0]), sts, obs)
    assert est.tolist() != [0.0, 0.0] and math.isfinite(err)
    assert est == pytest.approx(GOLD_FALLBACK, abs=1e-6)


def test_received_levels_do_not_change_the_estimate(monkeypatch, terrain):
    """No RSS term: the fix depends on bearings and SNR weights only."""
    def run(top):
        return _collector(monkeypatch, terrain, T2, ST4, _rss_obs(top))[0]

    off = run(20.0)
    for top in (39.9, 40.5, 60.0, 85.0, 105.0):             # old RSS switch at 40 dB, saturation at 80 dB
        assert run(top).tobytes() == off.tobytes()
    assert np.max(np.abs(off - T2[:2])) < 150.0             # 1-2 deg bearing errors at 2-3 km: ~50-100 m


def test_clamp_to_injected_bounds(monkeypatch, terrain):
    sts = ST4[:3]
    cases = (((3500.0, 500.0), (2000.0, None)), ((-500.0, -4000.0), (None, -1500.0)),
             ((-6000.0, 6000.0), (-3000.0, 2500.0)), ((300.0, 200.0), (None, None)))
    for p, expected in cases:
        p3 = np.array([p[0], p[1], 250.0])
        est, err, _, _ = _collector(monkeypatch, terrain, p3, sts, _exact(sts, p3))
        assert est.dtype == np.float64 and est.shape == (2,)
        for i, e in enumerate(expected):
            if e is None:
                assert abs(est[i] - p[i]) < 2.0, (p, est)
            else:
                assert est[i] == e, (p, est)
        assert err == np.linalg.norm(est - p3[:2])


def test_origin_start_when_inlier_wls_fails(monkeypatch, terrain):
    obs = _exact(ST4[:3], T2)
    obs[0] = (obs[0][0], 30.0, float("nan"))                 # NaN SNR -> NaN weight -> lstsq fails
    est, err, _, _ = _collector(monkeypatch, terrain, T2, ST4[:3], obs)
    assert est.tolist() == [0.0, 0.0] and err == np.linalg.norm(T2[:2])


def test_collector_forwarding_weights_and_error(monkeypatch, terrain):
    atmo, vel, lines = object(), np.array([3.0, -4.0, 0.5]), [(110.0, 0.5), (220.0, 0.25)]
    kw = dict(atmo=atmo, source_vel=vel, wind_speed=7.25, source_strength=0.0375,
              spectral_lines=lines, gs_windscreen_db=17.5, source_power_w=0.126)
    obs = [(_bearing(s, T2) + o, 30.0, snr) for s, o, snr in zip(ST4, OFF4, (25.0, 3.0, 14.0, 8.0))]
    est, err, calls, rng = _collector(monkeypatch, terrain, T2, ST4, obs, **kw)
    assert len(calls) == 4 and all(c[3] is s for c, s in zip(calls, ST4))        # station order
    assert all(c[0] is terrain and c[1] is rng and c[2] is T2 for c in calls)
    assert all(c[4].keys() == kw.keys() and all(c[4][k] is kw[k] for k in kw) for c in calls)
    assert err == np.linalg.norm(est - T2[:2]) and isinstance(err, np.floating)
    _, _, calls, _ = _collector(monkeypatch, terrain, T2, ST4, obs)
    assert calls[0][4] == dict(atmo=None, source_vel=None, wind_speed=5.0, source_strength=0.01,
                               spectral_lines=None, gs_windscreen_db=15.0, source_power_w=None)
    zero = [(o[0], o[1], 0.0 if i == 1 else o[2]) for i, o in enumerate(obs)]
    neg = [(o[0], o[1], -7.0 if i == 1 else o[2]) for i, o in enumerate(obs)]
    e0 = _collector(monkeypatch, terrain, T2, ST4, zero)[0]
    assert _collector(monkeypatch, terrain, T2, ST4, neg)[0].tobytes() == e0.tobytes()   # max(snr, 0)
    assert est.tobytes() != e0.tobytes()                                         # SNR weights used


# ── solver: triangulate_bearings ───────────────────────────────


def test_triangulate_bearings_contract(monkeypatch, terrain):
    params = inspect.signature(t.triangulate_bearings).parameters.values()
    pk, kw = inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
    assert [p.name for p in params if p.kind is pk] == ["valid_gs", "bearings", "snrs", "dbs"]
    assert [p.name for p in params if p.kind is kw] == ["x_min", "x_max", "y_min", "y_max"]
    assert all(p.default is inspect.Parameter.empty for p in params)
    bounds = dict(x_min=terrain.x_min, x_max=terrain.x_max, y_min=terrain.y_min, y_max=terrain.y_max)

    def solve(stations, obs):
        return t.triangulate_bearings(stations, [o[0] for o in obs], [o[2] for o in obs],
                                      [o[1] for o in obs], **bounds)

    for n in (0, 1):
        with pytest.raises(ValueError):
            solve(ST4[:n], _exact(ST4[:n], T2))
    obs = _exact(ST_T, T2, [0.0, 0.0, 0.0, 10.1 * DEG])
    est, inl = solve(ST_T, obs)
    assert type(inl) is list and inl == [0, 1, 2]
    assert est.dtype == np.float64 and est.shape == (2,)
    assert est.tobytes() == _collector(monkeypatch, terrain, T2, ST_T, obs)[0].tobytes()  # = the collector
    assert solve(ST_T, _exact(ST_T, T2, [0.0, 0.0, 0.0, 9.9 * DEG]))[1] == [0, 1, 2, 3]
    tie = [(_bearing(s, p), 30.0, 20.0) for s, p in zip(ST_TIE, (PT, PT, QT, QT))]
    assert solve(ST_TIE, tie)[1] == [0, 1]                    # weight tie: the first pair wins
    src, s_in, s_out, s_far, s_far2, ob = _filter_case()     # collector = solver on all stations
    all_obs = [ob["out"], ob["in"], ob["far"], ob["far2"]]
    est_all = _collector(monkeypatch, terrain, src, [s_out, s_in, s_far, s_far2], all_obs)[0]
    assert est_all.tobytes() == solve([s_out, s_in, s_far, s_far2], all_obs)[0].tobytes()
    sts, fobs = _fallback_case()
    assert solve(sts, fobs)[1] == [0, 1, 2]                  # < 2 inliers -> all stations
    ro = [s.copy() for s in ST_T]
    for s in ro:
        s.setflags(write=False)                               # read-only station arrays
    az_l, snr_l, db_l = [o[0] for o in obs], [o[2] for o in obs], [o[1] for o in obs]
    copies = (list(az_l), list(snr_l), list(db_l))
    est2, _ = t.triangulate_bearings(ro, az_l, snr_l, db_l, **bounds)    # the exact lists passed in
    assert est2.tobytes() == est.tobytes()
    assert (az_l, snr_l, db_l) == copies                     # inputs unchanged
    assert solve(ST4, _rss_obs(60.0))[0].tobytes() == solve(ST4, _rss_obs(20.0))[0].tobytes()   # levels unused
