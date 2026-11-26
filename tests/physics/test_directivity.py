"""Source directivity: omnidirectional source."""
from __future__ import annotations

import numpy as np
import pytest

from tests import targets as t

SRC = np.array([100.0, -50.0, 400.0])


@pytest.mark.parametrize("el_deg", (-90.0, -60.0, -10.0, 0.0, 10.0, 60.0, 90.0))
@pytest.mark.parametrize("az_deg", (0.0, 135.0, -100.0))
def test_directivity_is_zero_in_every_direction(el_deg: float, az_deg: float) -> None:
    el, az = np.radians(el_deg), np.radians(az_deg)
    d_hat = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    assert t.source_directivity_db(SRC, SRC + 750.0 * d_hat) == 0.0


def test_directivity_is_zero_for_coincident_points() -> None:
    assert t.source_directivity_db(SRC, SRC.copy()) == 0.0
