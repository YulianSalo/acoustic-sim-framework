"""Shaft-order engine lines from [3] Fig. 2b (Zaritskyi & Ponomarenko 2025)."""
from __future__ import annotations

import numpy as np
import pytest

from acoustic_tracking.sound_source.models import piston_fixed_wing as pfw

SIG = pfw.PistonEngineSignature
# [3] Fig. 2b peak frequencies (Hz), digitised, for the kept shaft orders; least-squares
# shaft rate 86.41 Hz = 5185 rpm (residuals <= 6 Hz: digitising)
FIG2B_HZ = (347.1, 516.3, 603.6, 685.5, 781.0, 860.1, 952.9, 1037.5, 1122.1, 1299.4, 1555.9)


def speed_for_rpm(rpm: float) -> float:
    """Airspeed that gives this shaft rpm in the linear f0(v) map (inside the envelope)."""
    s = SIG()
    f0 = rpm / 60.0 * pfw.PFW_N_CYL
    return s.v_min + (f0 - s.f0_min) / (s.f0_max - s.f0_min) * (s.v_max - s.v_min)


@pytest.mark.parametrize("v", [30.0, 35.0, 38.7, 42.0, 60.0])
def test_lines_are_shaft_orders_of_the_firing_frequency(v) -> None:
    s = SIG()
    f_shaft = s.fundamental(v) / pfw.PFW_N_CYL
    lines = s.spectral_lines(v)
    assert [f for f, _ in lines] == pytest.approx([m * f_shaft for m in pfw.PFW_SHAFT_ORDERS], rel=1e-12)
    assert sum(w for _, w in lines) == pytest.approx(1.0, rel=1e-12)


def test_weights_are_amplitude_squared_and_order_6_is_strongest() -> None:
    w = np.array([w for _, w in SIG().spectral_lines(40.0)])
    a = np.array(pfw.PFW_SHAFT_ORDER_AMPS)
    assert w == pytest.approx(a ** 2 / (a ** 2).sum(), rel=1e-12)
    assert pfw.PFW_SHAFT_ORDERS[int(np.argmax(w))] == 6
    assert 10 * np.log10(w.min() / w.max()) >= -12.0                 # kept: within -12 dB


def test_lines_match_fig2b_at_5185_rpm() -> None:
    lines = SIG().spectral_lines(speed_for_rpm(5185.0))
    assert [f for f, _ in lines] == pytest.approx(FIG2B_HZ, abs=6.0)


def test_firing_fundamental_is_order_4() -> None:
    s = SIG()
    f0 = s.fundamental(40.0)
    assert s.spectral_lines(40.0)[0][0] == pytest.approx(f0, rel=1e-12)
    assert pfw.PFW_SHAFT_ORDERS[0] == pfw.PFW_N_CYL


def test_no_resonance_cluster_and_resonance_draw_has_no_effect() -> None:
    s = SIG()
    before = s.spectral_lines(40.0)
    s.randomise_resonance(np.random.default_rng(3))
    assert s.spectral_lines(40.0) == before
    assert len(before) == len(pfw.PFW_SHAFT_ORDERS) == 11


def test_generic_engine_signature_keeps_its_model() -> None:
    g = pfw.EngineSignature()
    lines = g.spectral_lines(60.0)
    assert len(lines) == g.n_harmonics + g.n_res_lines
    f0 = g.fundamental(60.0)
    assert [f for f, _ in lines[: g.n_harmonics]] == pytest.approx([n * f0 for n in range(1, 6)])
