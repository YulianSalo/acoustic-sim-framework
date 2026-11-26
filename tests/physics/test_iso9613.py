"""Atmospheric absorption against ISO 9613-2:1996 Table 2 (48 table values, tolerance max(3 %, 0.05 dB/km))."""
from __future__ import annotations

import numpy as np

from tests import targets as t

# ISO 9613-2:1996 Table 2: alpha in dB/km at 8 octave midbands.
# Columns: 63, 125, 250, 500, 1k, 2k, 4k, 8k Hz.
# Rows: (temperature degC, relative humidity %, alphas).
TABLE2 = (
    (10, 70, (0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117.0)),
    (20, 70, (0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6)),
    (30, 70, (0.1, 0.3, 1.0, 3.1, 7.4, 12.7, 23.1, 59.3)),
    (15, 20, (0.3, 0.6, 1.2, 2.7, 8.2, 28.2, 88.8, 202.0)),
    (15, 50, (0.1, 0.5, 1.2, 2.2, 4.2, 10.8, 36.2, 129.0)),
    (15, 80, (0.1, 0.3, 1.1, 2.4, 4.1, 8.3, 23.7, 82.8)),
)
P_KPA = 101.325


def midband_freq(k: int) -> float:
    """Exact midband frequency 1000 * 10**(3k/10), k = -4..3."""
    return 1000.0 * 10.0 ** (3.0 * k / 10.0)


def table2_comparison():
    """List of (theta, rh, f, calc, table_value, tolerance)."""
    rows = []
    for theta, rh, values in TABLE2:
        for k, value in zip(range(-4, 4), values):
            f = midband_freq(k)
            calc = t.absorption_coefficient(f, theta + 273.15, rh, P_KPA) * 1000.0
            rows.append((theta, rh, f, calc, value, max(0.03 * value, 0.05)))
    return rows


def test_table2():
    rows = table2_comparison()
    assert len(rows) == 48
    bad = [r for r in rows if abs(r[3] - r[4]) > r[5]]
    assert not bad, "outside tolerance (theta, rh, f, calc, table, tol): " + repr(bad)
    # sanity: the comparison is not vacuous
    assert np.isfinite([r[3] for r in rows]).all()
