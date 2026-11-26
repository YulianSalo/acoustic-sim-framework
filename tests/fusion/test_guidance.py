"""Tracking-UAV guidance (fusion/guidance.py).

The large-manoeuvre extension of ``step_altitude_control`` (the ``t >= large_end_t`` block),
the search direction and the EKF / proportional-navigation blend, the sustained azimuth
offset, the altitude setpoint and the offset state. Values are distinct per item, z is
non-zero everywhere, and each test fails when the check it names is removed.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from tests import targets as t

GS_XY = np.array([1500.5, -820.25])
EKF_POS = np.array([300.5, 120.0, 455.0])


def _series(n, start, step):
    return [start + step * i for i in range(n)]


def _call(state, cfg, tm, z, inten, snr, int_h, snr_h, *, in_follow=True):
    """One controller step; the caller appends the sample to the histories afterwards (as ``run_scenario``)."""
    dec = t.step_altitude_control(
        state, cfg, tm, np.array([210.5, -75.25, z]), 215.5, inten, snr, True, in_follow,
        np.array([0.6, 0.0, 0.8]), int_h, snr_h, False, EKF_POS, GS_XY)
    int_h.append(inten)
    snr_h.append(snr)
    return dec


def _triggered(t0, z, snr, base):
    """Controller with a large manoeuvre triggered at ``t0`` (intensity fell > 5 % over 20 s)."""
    state, cfg = t.make_alt_state(), t.alt_cfg()
    int_h, snr_h = _series(130, base, -1.0e-12), _series(130, snr - 1.3, 0.001)
    dec = _call(state, cfg, t0, z, base - 1.5e-9, snr, int_h, snr_h)
    assert state.large_active and dec.large_active
    assert state.large_end_t == t0 + cfg.obs_plateau_hold_s
    assert state.snr_at_trigger == snr and state.large_target_z != 0.0 and not state.extending
    return state, cfg


# ── altitude controller ─────────────────────────────────────────


def test_large_manoeuvre_extension_is_taken_while_growing():
    state, cfg = _triggered(100.4, 640.0, 12.3, 9.0e-9)
    target = state.large_target_z
    # hold expired (t >= large_end_t = 150.4): intensity above its value 5 s ago and SNR above the trigger SNR
    int_h, snr_h = _series(260, 7.5e-9, 1.0e-12), _series(260, 12.0, 0.01)
    t1, t2, t3 = 151.0, 151.0 + cfg.dt, 151.0 + 2 * cfg.dt
    dec = _call(state, cfg, t1, 652.5, 9.9e-9, 14.7, int_h, snr_h)
    assert state.large_end_t == t1 + cfg.dt
    assert state.extending is True and state.large_active is True
    assert dec.large_active is True and dec.large_target_z == state.large_target_z == target
    # follow-up: still growing, the extension is renewed from the new time
    dec = _call(state, cfg, t2, 661.25, 10.4e-9, 15.2, int_h, snr_h)
    assert state.large_end_t == t2 + cfg.dt
    assert state.extending is True and state.large_active is True and dec.large_active is True
    # growth stops (intensity not above its value 5 s ago): the extension and the manoeuvre end at once
    dec = _call(state, cfg, t3, 668.75, 6.9e-9, 14.5, int_h, snr_h)
    assert state.extending is False and state.large_active is False
    assert dec.large_active is False and dec.large_target_z == 0.0 and not dec.regression_active
    # follow-up: no manoeuvre restarts (intensity high, history short, cooldown elapsed)
    dec = _call(state, cfg, t3 + cfg.dt, 671.5, 10.0e-9, 14.9, int_h, snr_h)
    assert state.large_active is False and state.extending is False and dec.large_active is False


def test_large_manoeuvre_extension_is_not_taken_without_growth():
    # (a) intensity growing but SNR not above the trigger SNR (equal)
    state, cfg = _triggered(212.6, 733.5, 9.8, 8.4e-9)
    end = state.large_end_t
    int_h, snr_h = _series(260, 6.9e-9, 1.0e-12), _series(260, 9.0, 0.003)
    t1 = 263.0
    dec = _call(state, cfg, t1, 741.0, 8.8e-9, 9.8, int_h, snr_h)
    assert state.large_active is False and state.extending is False and dec.large_active is False
    assert state.large_end_t == end
    dec = _call(state, cfg, t1 + cfg.dt, 744.25, 9.1e-9, 10.6, int_h, snr_h)   # follow-up: no new extension
    assert state.large_active is False and state.extending is False and dec.large_active is False
    assert state.large_end_t == end
    # (b) SNR above the trigger SNR but intensity not above its value 5 s ago
    state, cfg = _triggered(318.2, 561.75, 16.1, 7.7e-9)
    end = state.large_end_t
    int_h, snr_h = _series(260, 7.0e-9, 1.0e-12), _series(260, 15.0, 0.004)
    t1 = 369.0
    dec = _call(state, cfg, t1, 570.5, 6.8e-9, 17.4, int_h, snr_h)
    assert state.large_active is False and state.extending is False and dec.large_active is False
    assert state.large_end_t == end
    dec = _call(state, cfg, t1 + cfg.dt, 573.0, 7.4e-9, 17.9, int_h, snr_h)   # follow-up: no new extension
    assert state.large_active is False and state.extending is False and dec.large_active is False
    assert state.large_end_t == end


# ── search direction and blend ──────────────────────────────────


def test_search_direction_points_to_the_fix_at_the_vehicle_height():
    gs, pos = np.array([1500.5, -820.25]), np.array([210.5, -75.25, 215.5])
    out = t.search_direction(gs, pos)
    d3d = np.array([gs[0], gs[1], pos[2]]) - pos
    assert out.shape == (3,) and out.dtype == np.float64
    assert out.tobytes() == (d3d / np.linalg.norm(d3d)).tobytes()
    assert out[2] == 0.0 and out[0] > 0.0 > out[1]
    assert np.array_equal(pos, [210.5, -75.25, 215.5]) and np.array_equal(gs, [1500.5, -820.25])
    # follow-up: another pose and fix
    gs2, pos2 = np.array([-310.75, 905.5]), np.array([88.25, 402.5, 640.0])
    out2 = t.search_direction(gs2, pos2)
    d2 = np.array([gs2[0], gs2[1], pos2[2]]) - pos2
    assert out2.tobytes() == (d2 / np.linalg.norm(d2)).tobytes() and out2[2] == 0.0


def test_search_direction_zero_distance_gives_zeros_without_nan():
    pos = np.array([210.5, -75.25, 215.5])
    out = t.search_direction(pos[:2].copy(), pos)
    assert out.shape == (3,) and np.array_equal(out, np.zeros(3)) and not np.isnan(out).any()
    # follow-up: a normal call right after
    gs = np.array([1500.5, -820.25])
    d3d = np.array([gs[0], gs[1], pos[2]]) - pos
    assert t.search_direction(gs, pos).tobytes() == (d3d / np.linalg.norm(d3d)).tobytes()


_BLEND_POS = np.array([210.5, -75.25, 215.5])
_BLEND_EST = np.array([600.25, 130.5, 455.75])
_BLEND_DIR = np.array([0.6, -0.48, 0.64])        # unit vector


def _blend(direction=_BLEND_DIR, pos=_BLEND_POS, *, initialised=True, est_pos=_BLEND_EST, position_std=40.0,
           prev_los=None, threshold=150.0, exponent=2.0, use_pn=True, pn_gain=3.0, dt=0.2):
    prev = np.zeros(3) if prev_los is None else prev_los
    return t.blend_direction(
        direction, pos, initialised=initialised, est_pos=est_pos, position_std=position_std, prev_los=prev,
        convergence_threshold=threshold, blend_exponent=exponent, use_pn=use_pn, pn_gain=pn_gain, dt=dt), prev


def _oracle(direction, pos, est_pos, std, prev_los, threshold, exponent, use_pn, pn_gain, dt):
    """The reference expressions (bearing blended with the EKF direction, optional PN)."""
    w = float(np.clip(1.0 - std / threshold, 0.0, 1.0) ** exponent)
    d3d = est_pos - pos
    ekf_dir = d3d / np.linalg.norm(d3d)
    if use_pn and np.linalg.norm(prev_los) > 1e-6:
        pn_dir = ekf_dir + pn_gain * dt * ((ekf_dir - prev_los) / dt)
        n = np.linalg.norm(pn_dir)
        ekf_dir = pn_dir / n if n > 1e-6 else ekf_dir
    blended = (1.0 - w) * direction + w * ekf_dir
    return blended / np.linalg.norm(blended), ekf_dir.copy()


def _follow_up(prev_los):
    """A normal blend call that consumes the returned ``prev_los`` (no PN term when it is zeros)."""
    (out, new_prev), _ = _blend(position_std=55.5, prev_los=prev_los, use_pn=False, exponent=1.0)
    want, want_prev = _oracle(_BLEND_DIR, _BLEND_POS, _BLEND_EST, 55.5, prev_los, 150.0, 1.0, False, 3.0, 0.2)
    assert out.tobytes() == want.tobytes() and new_prev.tobytes() == want_prev.tobytes()


def test_blend_not_initialised_returns_the_input_even_with_finite_std():
    prev = np.array([0.0, 0.8, 0.6])
    (out, new_prev), _ = _blend(initialised=False, position_std=40.0, prev_los=prev)
    assert out is _BLEND_DIR and new_prev is prev
    _follow_up(new_prev)


def test_blend_weight_zero_returns_the_input():
    prev = np.array([0.0, 0.8, 0.6])
    for std in (150.0, 220.5):                       # at and above the convergence threshold
        (out, new_prev), _ = _blend(position_std=std, prev_los=prev)
        assert out is _BLEND_DIR and new_prev is prev
    _follow_up(prev)


def test_blend_without_pn_uses_the_bearing_blend_only():
    prev = np.array([0.0, 0.8, 0.6])
    (out, new_prev), _ = _blend(use_pn=False, prev_los=prev)
    want, want_prev = _oracle(_BLEND_DIR, _BLEND_POS, _BLEND_EST, 40.0, prev, 150.0, 2.0, False, 3.0, 0.2)
    assert out.tobytes() == want.tobytes() and new_prev.tobytes() == want_prev.tobytes()
    assert new_prev is not prev and np.linalg.norm(new_prev) == pytest.approx(1.0)
    _follow_up(new_prev)


def test_blend_pn_with_zero_prev_los_adds_no_pn_term():
    zeros = np.zeros(3)
    (out, new_prev), _ = _blend(use_pn=True, prev_los=zeros)
    want, want_prev = _oracle(_BLEND_DIR, _BLEND_POS, _BLEND_EST, 40.0, zeros, 150.0, 2.0, True, 3.0, 0.2)
    assert out.tobytes() == want.tobytes() and new_prev.tobytes() == want_prev.tobytes()
    (no_pn, _), _ = _blend(use_pn=False, prev_los=zeros)
    assert out.tobytes() == no_pn.tobytes()          # identical to the PN-off result
    assert np.array_equal(zeros, np.zeros(3))
    _follow_up(new_prev)


@pytest.mark.parametrize("exponent", [2.0, 1.0])
def test_blend_pn_with_prev_los_matches_the_reference_expression(exponent):
    prev = np.array([0.3, 0.1, 0.9486832980505138])
    (out, new_prev), _ = _blend(use_pn=True, prev_los=prev, exponent=exponent, position_std=62.5, pn_gain=2.5)
    want, want_prev = _oracle(_BLEND_DIR, _BLEND_POS, _BLEND_EST, 62.5, prev, 150.0, exponent, True, 2.5, 0.2)
    assert out.tobytes() == want.tobytes() and new_prev.tobytes() == want_prev.tobytes()
    (plain, plain_prev), _ = _blend(use_pn=False, prev_los=prev, exponent=exponent, position_std=62.5, pn_gain=2.5)
    assert plain_prev.tobytes() != new_prev.tobytes()  # the PN term changed the carried line of sight
    assert np.array_equal(prev, [0.3, 0.1, 0.9486832980505138])
    _follow_up(new_prev)


def test_blend_est_pos_equal_to_pos_changes_nothing():
    prev = np.array([0.0, 0.8, 0.6])
    (out, new_prev), _ = _blend(est_pos=_BLEND_POS.copy(), prev_los=prev)
    assert out is _BLEND_DIR and new_prev is prev and not np.isnan(new_prev).any()
    _follow_up(new_prev)


def test_blend_cancelling_vectors_keep_the_direction_and_set_prev_los():
    d3d = np.array([3.0, 4.0, 12.0])
    pos = np.array([210.5, -75.25, 215.5])
    ekf_dir = (pos + d3d - pos) / np.linalg.norm(pos + d3d - pos)
    opposite = -ekf_dir                              # weight 0.5 (std 75, threshold 150, exponent 1): sum is zero
    prev = np.array([0.0, 0.8, 0.6])
    (out, new_prev), _ = _blend(opposite, pos, est_pos=pos + d3d, position_std=75.0, exponent=1.0,
                                use_pn=False, prev_los=prev)
    assert out is opposite and np.array_equal(out, opposite) and not np.isnan(out).any()
    assert new_prev.tobytes() == ekf_dir.tobytes() and new_prev is not prev
    _follow_up(new_prev)


# ── sustained offset, altitude target, offset state ──


def _dir(x=0.6, y=-0.48, z=0.64):
    return np.array([x, y, z])


def _offset(direction, state, *, tm=100.5, snr_db=10.25, enabled=True, not_observing=True,
            large_active_prev=False, snr_gate_db=15.0, wait_s=20.0, az_offset_deg=15.0):
    return t.observability_offset(
        direction, state, t=tm, snr_db=snr_db, enabled=enabled, not_observing=not_observing,
        large_active_prev=large_active_prev, snr_gate_db=snr_gate_db, wait_s=wait_s,
        az_offset_deg=az_offset_deg)


def _rotated(direction, sign, az_deg):
    """The reference rotation of the horizontal part, then its renormalisation (z untouched)."""
    daz = np.radians(az_deg * sign)
    cos_d, sin_d = np.cos(daz), np.sin(daz)
    out = np.array(direction, dtype=float)
    out[0] = direction[0] * cos_d - direction[1] * sin_d
    out[1] = direction[0] * sin_d + direction[1] * cos_d
    out[:2] /= np.linalg.norm(out[:2])
    return out


def _heading(d):
    return float(np.arctan2(d[1], d[0]))


def test_offset_first_trigger_sets_the_flip_time_and_rotates():
    state, d = t.OffsetState(), _dir()
    d0 = d.copy()
    assert _offset(d, state, tm=100.5, wait_s=20.0, az_offset_deg=15.0) is None
    assert state.flip_t == 120.5 and state.sign == 1.0          # first set: no flip, sign unchanged
    assert d.tobytes() == _rotated(d0, 1.0, 15.0).tobytes()
    assert _heading(d) == pytest.approx(_heading(d0) + np.radians(15.0), abs=1e-12)
    # follow-up: before the flip time the same sign is applied and the flip time is kept
    d2 = _dir(-0.2, 0.7, 0.55)
    d2_0 = d2.copy()
    _offset(d2, state, tm=100.7, wait_s=20.0, az_offset_deg=15.0)
    assert state.flip_t == 120.5 and state.sign == 1.0
    assert d2.tobytes() == _rotated(d2_0, 1.0, 15.0).tobytes()


def test_offset_does_not_flip_before_the_flip_time():
    state, d = t.OffsetState(sign=-1.0, flip_t=130.25), _dir(0.3, 0.5, 0.45)
    d0 = d.copy()
    _offset(d, state, tm=125.75, wait_s=11.5, az_offset_deg=12.5)
    assert state.sign == -1.0 and state.flip_t == 130.25
    assert d.tobytes() == _rotated(d0, -1.0, 12.5).tobytes()
    d1 = _dir(0.3, 0.5, 0.45)                                    # follow-up one step before the flip time
    _offset(d1, state, tm=130.0, wait_s=11.5, az_offset_deg=12.5)
    assert state.sign == -1.0 and state.flip_t == 130.25
    assert d1.tobytes() == d.tobytes()


def test_offset_flips_exactly_at_the_flip_time():
    state, d = t.OffsetState(sign=1.0, flip_t=130.25), _dir(0.55, -0.35, 0.72)
    d0 = d.copy()
    _offset(d, state, tm=130.25, wait_s=12.5, az_offset_deg=10.0)
    assert state.sign == -1.0 and state.flip_t == 142.75         # t == flip_t flips (>=)
    assert d.tobytes() == _rotated(d0, -1.0, 10.0).tobytes()    # the new sign is applied at once
    d2 = _dir(0.55, -0.35, 0.72)                                 # follow-up: no second flip
    _offset(d2, state, tm=130.45, wait_s=12.5, az_offset_deg=10.0)
    assert state.sign == -1.0 and state.flip_t == 142.75
    assert d2.tobytes() == d.tobytes()


def test_offset_rotates_the_horizontal_part_in_place_and_renormalises_it():
    state = t.OffsetState()
    d = _dir(0.3, 0.4, 0.8)                                      # horizontal norm 0.5, not 1
    same = d
    assert _offset(d, state, tm=44.25, wait_s=9.0, az_offset_deg=22.5) is None
    assert d is same and d[2] == 0.8                             # in place, z untouched
    assert np.linalg.norm(d[:2]) == pytest.approx(1.0, abs=1e-12)
    assert _heading(d) == pytest.approx(np.arctan2(0.4, 0.3) + np.radians(22.5), abs=1e-12)
    assert d.tobytes() == _rotated(_dir(0.3, 0.4, 0.8), 1.0, 22.5).tobytes()
    # follow-up on a read-write view of another vector, same state
    d2 = _dir(-0.5, -0.1, 0.3)
    _offset(d2, state, tm=44.45, wait_s=9.0, az_offset_deg=22.5)
    assert d2.tobytes() == _rotated(_dir(-0.5, -0.1, 0.3), 1.0, 22.5).tobytes()


def test_offset_disabled_is_a_no_op():
    state, d = t.OffsetState(), _dir(0.2, 0.9, 0.35)
    _offset(d, state, enabled=False)
    assert d.tobytes() == _dir(0.2, 0.9, 0.35).tobytes()
    assert state.sign == 1.0 and state.flip_t == -1.0
    _offset(d, state, enabled=True, tm=70.25, wait_s=14.0)       # follow-up: acts again
    assert state.flip_t == 84.25 and d.tobytes() != _dir(0.2, 0.9, 0.35).tobytes()


def test_offset_zero_direction_is_a_no_op():
    state = t.OffsetState()
    for d in (np.zeros(3), np.array([4.0e-7, 3.0e-7, 0.0])):    # norm 0 and norm 5e-7 (<= 1e-6)
        before = d.copy()
        _offset(d, state)
        assert d.tobytes() == before.tobytes() and not np.isnan(d).any()
        assert state.sign == 1.0 and state.flip_t == -1.0
    _offset(_dir(0.1, 0.6, 0.5), state, tm=33.5, wait_s=7.0)     # follow-up: a normal call
    assert state.flip_t == 40.5


def test_offset_snr_equal_to_the_gate_is_a_no_op():
    state, d = t.OffsetState(), _dir(0.45, -0.3, 0.6)
    _offset(d, state, snr_db=17.5, snr_gate_db=17.5)             # strict "<"
    assert d.tobytes() == _dir(0.45, -0.3, 0.6).tobytes()
    assert state.sign == 1.0 and state.flip_t == -1.0
    _offset(d, state, snr_db=17.49, snr_gate_db=17.5, tm=61.75, wait_s=5.5)   # follow-up just below
    assert state.flip_t == 67.25 and d.tobytes() != _dir(0.45, -0.3, 0.6).tobytes()


def test_offset_not_observing_false_is_a_no_op():
    state, d = t.OffsetState(), _dir(0.65, 0.25, 0.4)
    _offset(d, state, not_observing=False)
    assert d.tobytes() == _dir(0.65, 0.25, 0.4).tobytes()
    assert state.sign == 1.0 and state.flip_t == -1.0
    _offset(d, state, not_observing=True, tm=88.5, wait_s=6.25)  # follow-up
    assert state.flip_t == 94.75 and d.tobytes() != _dir(0.65, 0.25, 0.4).tobytes()


def test_offset_is_suppressed_while_the_previous_step_had_a_large_manoeuvre():
    state, d = t.OffsetState(), _dir(0.35, 0.55, 0.62)
    _offset(d, state, large_active_prev=True)
    assert d.tobytes() == _dir(0.35, 0.55, 0.62).tobytes()
    assert state.sign == 1.0 and state.flip_t == -1.0
    _offset(d, state, large_active_prev=False, tm=52.25, wait_s=8.75)   # follow-up
    assert state.flip_t == 61.0 and d.tobytes() != _dir(0.35, 0.55, 0.62).tobytes()


def test_offset_flip_time_is_sticky_when_the_conditions_drop():
    state = t.OffsetState()
    _offset(_dir(0.4, 0.3, 0.7), state, tm=50.0, wait_s=8.5)
    assert state.flip_t == 58.5 and state.sign == 1.0
    quiet = _dir(0.25, 0.6, 0.5)
    _offset(quiet, state, tm=52.0, wait_s=8.5, not_observing=False)         # not-observing drops
    _offset(quiet, state, tm=54.0, wait_s=8.5, snr_db=20.0, snr_gate_db=15.0)   # SNR above the gate
    _offset(quiet, state, tm=55.0, wait_s=8.5, large_active_prev=True)      # a large manoeuvre was active
    assert quiet.tobytes() == _dir(0.25, 0.6, 0.5).tobytes()
    assert state.flip_t == 58.5 and state.sign == 1.0
    d = _dir(0.25, 0.6, 0.5)
    _offset(d, state, tm=60.25, wait_s=8.5)                                  # next eligible call flips at once
    assert state.sign == -1.0 and state.flip_t == 68.75
    assert d.tobytes() == _rotated(_dir(0.25, 0.6, 0.5), -1.0, 15.0).tobytes()


def _dec(**kw):
    base = dict(large_target_z=0.0, regression_target_z=0.0, small_boost=0.0, el_boost=0.0,
                large_active=False, regression_active=False)
    return types.SimpleNamespace(**{**base, **kw})


def _args(**kw):
    args = dict(uav_z=640.5, terrain_z_here=210.25, min_z=240.0, uav_agl=300.0, max_agl=1500.0, db=22.5,
                dist=300.0, rendezvous_radius=100.0, alt_lead_m=30.0, converged=False, ekf_z=702.75,
                dec=_dec(), el_integral=0.0)
    args.update(kw)
    return args


def _reference_target(*, uav_z, terrain_z_here, min_z, uav_agl, max_agl, db, dist, rendezvous_radius, alt_lead_m,
                converged, ekf_z, dec, el_integral):
    """The reference expressions (priority chain, clip to [min_z, terrain + max_agl])."""
    cruise_z = terrain_z_here + uav_agl
    max_z = terrain_z_here + max_agl
    proximity = np.clip((db - 15) / 10, 0.0, 1.0)
    if converged:
        ekf_alt = float(np.clip(ekf_z, uav_z - 500.0, uav_z + 500.0))
        range_fraction = np.clip(dist / max(rendezvous_radius * 5.0, 1.0), 0.0, 1.0)
        altitude_lead = alt_lead_m * proximity * range_fraction
        target_z = cruise_z * (1 - proximity) + (ekf_alt + altitude_lead) * proximity
        target_z += dec.el_boost
    elif dec.large_active:
        target_z = dec.large_target_z
    elif dec.regression_active:
        target_z = dec.regression_target_z
    elif abs(el_integral) > np.radians(1.0):
        target_z = cruise_z + dec.el_boost
    else:
        target_z = cruise_z + dec.small_boost
    return np.clip(target_z, min_z, max_z)


def _check(**kw):
    """Call ``altitude_target`` and compare it bitwise with the written expressions."""
    args = _args(**kw)
    got = t.altitude_target(**args)
    want = _reference_target(**args)
    assert isinstance(got, np.float64) and got.tobytes() == np.asarray(want, dtype=np.float64).tobytes()
    return float(got)


def test_altitude_target_converged_has_priority_and_blends_the_ekf_altitude():
    # hand-derived: cruise 510, proximity 0.5, ekf_alt 700, lead 30 * 0.5 * 0.5 = 7.5 -> 255 + 353.75 + 4
    dec = _dec(large_active=True, large_target_z=888.0, regression_active=True, regression_target_z=555.5,
               el_boost=4.0, small_boost=-9.0)
    got = _check(terrain_z_here=210.0, uav_z=640.0, db=20.0, dist=250.0, ekf_z=700.0, converged=True, dec=dec)
    assert got == pytest.approx(612.75, abs=1e-9)
    # follow-up: not converged, the large manoeuvre target is used
    assert _check(terrain_z_here=210.0, uav_z=640.0, db=20.0, converged=False, dec=dec) == 888.0


def test_altitude_target_large_manoeuvre_wins_over_regression():
    both = _dec(large_active=True, large_target_z=777.25, regression_active=True, regression_target_z=555.5,
                el_boost=3.5, small_boost=-2.25)
    assert _check(dec=both, el_integral=0.5) == 777.25            # large before regression and el_integral
    only_reg = _dec(regression_active=True, regression_target_z=555.5, el_boost=3.5, small_boost=-2.25)
    assert _check(dec=only_reg, el_integral=0.5) == 555.5         # follow-up: regression alone


def test_altitude_target_elevation_integral_above_one_degree_takes_the_elevation_boost():
    dec = _dec(el_boost=6.75, small_boost=-3.25)
    assert _check(dec=dec, el_integral=1.5 * np.radians(1.0)) == 210.25 + 300.0 + 6.75
    assert _check(dec=dec, el_integral=-2.0 * np.radians(1.0)) == 210.25 + 300.0 + 6.75   # absolute value
    just_above = float(np.nextafter(np.radians(1.0), 1.0))
    assert _check(dec=dec, el_integral=just_above) == 210.25 + 300.0 + 6.75               # follow-up


def test_altitude_target_elevation_integral_at_one_degree_takes_cruise_and_small_boost():
    dec = _dec(el_boost=6.75, small_boost=-3.25)
    assert _check(dec=dec, el_integral=float(np.radians(1.0))) == 210.25 + 300.0 - 3.25    # strict ">"
    assert _check(dec=dec, el_integral=0.0) == 210.25 + 300.0 - 3.25                        # follow-up
    assert _check(dec=dec, el_integral=-float(np.radians(1.0))) == 210.25 + 300.0 - 3.25


def test_altitude_target_is_clipped_to_the_floor_and_the_ceiling():
    low = _dec(regression_active=True, regression_target_z=120.0)
    assert _check(dec=low, min_z=240.0) == 240.0                  # below the floor: min_z
    high = _dec(large_active=True, large_target_z=2500.0)
    assert _check(dec=high) == 210.25 + 1500.0                    # above terrain + max_agl
    assert _check(dec=_dec(small_boost=11.5)) == 210.25 + 300.0 + 11.5    # follow-up: inside, unchanged


@pytest.mark.parametrize("db, other_db", [(15.0, 5.0), (25.0, 35.0), (20.0, 17.5)])
def test_altitude_target_proximity_ramps_between_15_and_25_db(db, other_db):
    dec = _dec(el_boost=1.75)
    got = _check(converged=True, db=db, dec=dec)
    # hand-derived: cruise 510.25, ekf_alt 702.75, lead 30 * proximity * 0.6
    want = {15.0: 510.25 + 1.75, 25.0: 702.75 + 18.0 + 1.75, 20.0: 0.5 * 510.25 + 0.5 * (702.75 + 9.0) + 1.75}[db]
    assert got == pytest.approx(want, abs=1e-9)
    other = _check(converged=True, db=other_db, dec=dec)           # follow-up
    if db in (15.0, 25.0):
        assert other == got                                         # clipped to 0 and 1
    else:
        assert other != got


def test_altitude_target_range_fraction_is_clipped_and_scaled_by_five_rendezvous_radii():
    dec = _dec(el_boost=0.0)
    base = dict(converged=True, db=30.0, dec=dec, ekf_z=702.75)
    assert _check(dist=450.0, **base) == pytest.approx(702.75 + 30.0 * 0.9, abs=1e-9)   # 450 / 500
    assert _check(dist=900.0, **base) == pytest.approx(702.75 + 30.0, abs=1e-9)          # clipped to 1
    assert _check(dist=-20.0, **base) == pytest.approx(702.75, abs=1e-9)                 # clipped to 0
    assert _check(dist=0.5, rendezvous_radius=0.1, **base) == pytest.approx(702.75 + 15.0, abs=1e-9)   # denominator 1


def test_altitude_target_ekf_altitude_is_limited_to_500_m_around_the_vehicle():
    dec = _dec(el_boost=0.0)
    base = dict(converged=True, db=30.0, dist=0.0, dec=dec, uav_z=640.5, min_z=100.0)
    assert _check(ekf_z=1900.0, **base) == 640.5 + 500.0
    assert _check(ekf_z=-300.0, **base) == 640.5 - 500.0                                  # follow-up
    assert _check(ekf_z=702.75, **base) == 702.75


def test_offset_state_defaults_are_mutable_and_independent():
    a, b = t.OffsetState(), t.OffsetState()
    assert (a.sign, a.flip_t) == (1.0, -1.0) and (b.sign, b.flip_t) == (1.0, -1.0)
    a.sign, a.flip_t = -1.0, 73.5
    assert (b.sign, b.flip_t) == (1.0, -1.0)                       # instances do not share state
    assert (t.OffsetState().sign, t.OffsetState().flip_t) == (1.0, -1.0)   # nor does the class default change
    c = t.OffsetState(sign=-1.0, flip_t=12.25)
    assert (c.sign, c.flip_t) == (-1.0, 12.25)
