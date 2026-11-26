"""Free-field engine-line levels at a receiver (helper module for the paper scripts).

Per engine line of ``PistonEngineSignature``:
    L_n = L_W + 10·lg(w_n) − 10·lg(4π r²) − α(f_n)·r,
with α from ISO 9613-1 (``atmosphere.absorption_coefficient``) for the ISA atmosphere at
H_AIR = 175 m above a ground at GROUND_ASL = 500 m ASL and RH = 70 %. No terrain, ground effect,
directivity, Doppler or turbulence.

Provides ``lines_at`` (list of (frequency Hz, intensity W/m²)), ``isa`` (ISA temperature and
pressure), the constants ``WIND``, ``GROUND_ASL``, ``RH``, ``H_AIR`` and the range formatter ``fmt``.
Used by range_table.py, fig_noise_budget.py, fig_range.py, fig_absorption.py, fig_engine.py and
gs_doa_check.py. Not a script; nothing to run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401  (repository root on sys.path)

from acoustic_tracking.environment.atmosphere import absorption_coefficient  # noqa: E402
from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature  # noqa: E402

H_AIR = 175.0          # m AGL, mean height of the air-to-air path
WIND = 5.0             # m/s
GROUND_ASL = 500.0     # m, ground elevation for the ISA profile
RH = 70.0              # %, relative humidity


def isa(h_asl: float) -> tuple[float, float]:
    """ISA temperature (K) and pressure (kPa) at h_asl (m)."""
    T = 288.15 - 0.0065 * h_asl
    p = 101.325 * (T / 288.15) ** 5.2559
    return T, p


def lines_at(r: float, lw: float, speed_src: float = 40.0):
    """Free-field intensity (W/m²) of each engine line at slant range r (m), source level lw (dB)."""
    T, p = isa(GROUND_ASL + H_AIR)
    out = []
    for f, w in PistonEngineSignature().spectral_lines(speed_src):
        lvl = lw + 10 * np.log10(w) - 10 * np.log10(4 * np.pi * r * r) - absorption_coefficient(f, T, RH, p) * r
        out.append((f, 1e-12 * 10 ** (lvl / 10)))
    return out


def fmt(x: float) -> str:
    """Range for tables: '—' if zero, metres below 1 km, km above."""
    return "—" if x <= 0 else f"{x / 1000:.2f} km" if x >= 1000 else f"{x:.0f} m"
