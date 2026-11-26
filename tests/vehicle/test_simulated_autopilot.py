"""Vehicle: simulated autopilot (vehicle/follower/simulated_autopilot.py).

The harmonic helpers in the autopilot are copies of the source-trajectory ones (``vehicle/``
does not import ``sound_source/``), pinned by AST equality and by a draw-equality test (same
seed, same bits, same rng state).
"""
from __future__ import annotations

import ast
import inspect
import sys

import numpy as np
import pytest

from tests import targets as t

AP_NAME = "acoustic_tracking.vehicle.follower.simulated_autopilot"
AP = sys.modules[t.constrain_direction.__module__]
HELPERS = ("make_harmonics", "harmonic_value")
T_GRID = (0.0, 0.1, 3.7, 41.25, 123.456, 999.5)


def _function_dump(source: str, name: str) -> str:
    tree = ast.parse(source, feature_version=(3, 11))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(nodes) == 1, name
    return ast.dump(nodes[0], include_attributes=False)


def test_autopilot_is_the_bound_module():
    assert t.constrain_direction.__module__ == AP_NAME
    assert t.follower_speed_factory.__module__ == AP_NAME
    assert t.maneuver_speed_factor.__module__ == AP_NAME
    assert t.follower_speed_factory is AP.follower_speed_factory
    assert AP.__file__.endswith("simulated_autopilot.py")


@pytest.mark.parametrize("name", HELPERS)
def test_helper_copy_ast_equal_to_source_trajectory(name):
    """The copies are AST-equal (docstring, defaults, body) to the sound_source originals and are separate objects."""
    src_module = sys.modules[t.make_harmonics.__module__]
    copy = getattr(AP, name)
    original = getattr(t, name)
    assert copy is not original
    assert copy.__module__ == AP_NAME and original.__module__ == src_module.__name__
    assert _function_dump(inspect.getsource(AP), name) == _function_dump(inspect.getsource(src_module), name)
    assert copy.__defaults__ == original.__defaults__


def test_follower_helpers_use_the_local_copies():
    g = t.follower_speed_factory.__globals__
    assert g["make_harmonics"] is AP.make_harmonics
    assert g["harmonic_value"] is AP.harmonic_value
    assert g["make_harmonics"] is not t.make_harmonics


@pytest.mark.parametrize("seed", [0, 7, 20240229])
def test_follower_draws_equal_source_draws(seed):
    """Same seed -> same bits for the follower speed and the source speed factories, and the same rng state after."""
    rng_a, rng_b = np.random.default_rng(seed), np.random.default_rng(seed)
    f_follower = t.follower_speed_factory(rng_a, 31.5)
    f_source = t.source_speed_factory(rng_b, 31.5)
    for tm in T_GRID:
        assert np.float64(f_follower(tm)).tobytes() == np.float64(f_source(tm)).tobytes(), tm
    assert rng_a.bit_generator.state == rng_b.bit_generator.state
    assert rng_a.uniform() == rng_b.uniform()


@pytest.mark.parametrize("seed", [1, 99])
def test_harmonic_copies_consume_nine_draws_in_order(seed):
    rng_a, rng_b = np.random.default_rng(seed), np.random.default_rng(seed)
    h_copy = AP.make_harmonics(rng_a)
    h_orig = t.make_harmonics(rng_b)
    assert len(h_copy) == len(h_orig) == 3
    for ha, hb in zip(h_copy, h_orig):
        assert np.array(ha).tobytes() == np.array(hb).tobytes()
    ref = np.random.default_rng(seed)
    ref.uniform(size=9)
    assert rng_a.bit_generator.state == ref.bit_generator.state
    for tm in T_GRID:
        assert np.float64(AP.harmonic_value(h_copy, tm)).tobytes() == np.float64(t.harmonic_value(h_orig, tm)).tobytes()
