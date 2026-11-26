"""Deterministic synthetic terrain for tests.

Pure numpy, no randomness: base plane + Gaussian hills + one long ridge.
``height`` is the analytic surface; ``make_grid`` samples it on a 101 x 101
grid with 100 m spacing centred on the origin.
"""
from __future__ import annotations

import numpy as np

N_GRID = 101
SPACING_M = 100.0

# (cx, cy, amplitude_m, sigma_m)
_HILLS = (
    (-2500.0, 1500.0, 250.0, 600.0),
    (2000.0, -2200.0, 180.0, 800.0),
    (500.0, 3000.0, 300.0, 500.0),
)
_RIDGE_X = 1000.0
_RIDGE_AMP = 260.0
_RIDGE_SIGMA = 150.0
_RIDGE_HALF_LEN = 3500.0


def height(x, y):
    """Analytic terrain height (m) at metric (x, y); broadcasts over arrays."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = 300.0 + 0.01 * x + 0.005 * y
    for cx, cy, amp, sig in _HILLS:
        z = z + amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sig ** 2))
    taper = 1.0 / (1.0 + (np.abs(y) / _RIDGE_HALF_LEN) ** 8)
    z = z + _RIDGE_AMP * taper * np.exp(-0.5 * ((x - _RIDGE_X) / _RIDGE_SIGMA) ** 2)
    return z


def make_grid() -> dict[str, np.ndarray]:
    """``{x_m (101,), y_m (101,), elev (101, 101)}``; elev is indexed [y, x]."""
    axis = (np.arange(N_GRID) - N_GRID // 2) * SPACING_M
    xx, yy = np.meshgrid(axis, axis)
    return {"x_m": axis.copy(), "y_m": axis.copy(), "elev": height(xx, yy)}
