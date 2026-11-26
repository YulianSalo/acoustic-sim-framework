"""Angle conventions: ``wrap_to_pi``."""
from __future__ import annotations

import numpy as np
import pytest

from tests import targets as t

c = t.conventions
PI = np.pi


def reference_wrap(x):
    """The EKF innovation wrap, written out literally."""
    return (x + np.pi) % (2 * np.pi) - np.pi


def test_wrap_to_pi_pi_maps_to_minus_pi():
    assert c.wrap_to_pi(PI) == -PI
    assert c.wrap_to_pi(-PI) == -PI


def test_wrap_to_pi_full_turn():
    assert c.wrap_to_pi(2 * PI + 0.5) == pytest.approx(0.5, abs=1e-12)


def test_wrap_to_pi_grid_range_and_bitwise_reference():
    x = np.linspace(-10.0, 10.0, 200_001)
    r = c.wrap_to_pi(x)
    assert isinstance(r, np.ndarray) and r.shape == x.shape
    assert np.all(r >= -PI) and np.all(r < PI)
    np.testing.assert_array_equal(r.view(np.uint64), reference_wrap(x).view(np.uint64))


@pytest.mark.parametrize("x", [0.0, 1.0, -7.5, 1e6, np.nextafter(-PI, -np.inf)],
                         ids=["zero", "one", "neg", "large", "ulp-below-minus-pi"])
def test_wrap_to_pi_scalar_is_python_float_and_bitwise_reference(x):
    x = float(x)
    r = c.wrap_to_pi(x)
    assert isinstance(r, float)
    assert np.float64(r).view(np.uint64) == np.float64(reference_wrap(x)).view(np.uint64)
