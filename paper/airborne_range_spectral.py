"""Free-field engine-line levels at a receiver (helper module for the paper scripts).

Per engine line of ``PistonEngineSignature``:
    L_n = L_W + 10·lg(w_n) − 10·lg(4π r²) − α(f_n)·r,
with α from ISO 9613-1 (``atmosphere.absorption_coefficient``) for the scenario atmosphere of the
simulation (``AtmosphericProfile`` defaults: ISA temperature and pressure, RH = 60 % · exp(−z / 2000 m),
paper Sec. 4.4), evaluated by default at H_AIR = 175 m above a ground at GROUND_ASL = 500 m ASL
(675 m ASL: 10.6 °C, 42.8 % RH). No terrain, ground effect, directivity, Doppler or turbulence.

Provides ``lines_at`` (list of (frequency Hz, intensity W/m²)), ``isa`` (temperature and pressure),
``humidity`` (relative humidity), the profile ``ATM``, the constants ``WIND``, ``GROUND_ASL``,
``H_AIR`` and the range formatter ``fmt``.
Used by range_table.py, fig_noise_budget.py, fig_range.py, fig_absorption.py, fig_engine.py and
gs_doa_check.py. Not a script; nothing to run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401  (repository root on sys.path)

from acoustic_tracking.environment.atmosphere import AtmosphericProfile, absorption_coefficient  # noqa: E402
from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature  # noqa: E402

H_AIR = 175.0          # m AGL, mean height of the air-to-air path
WIND = 5.0             # m/s
GROUND_ASL = 500.0     # m, ground elevation for the ISA profile
ATM = AtmosphericProfile()   # scenario atmosphere (same defaults as the simulation)


def isa(h_asl: float) -> tuple[float, float]:
    """Temperature (K) and pressure (kPa) of the scenario profile at h_asl (m ASL)."""
    return float(ATM.temperature(h_asl)), float(ATM.pressure(h_asl))


def humidity(h_asl: float) -> float:
    """Relative humidity (%) of the scenario profile at h_asl (m ASL)."""
    return ATM.humidity(h_asl)


def lines_at(r: float, lw: float, speed_src: float = 40.0, h_asl: float = GROUND_ASL + H_AIR):
    """Free-field intensity (W/m²) of each engine line at slant range r (m), source level lw (dB),
    with the absorption of the scenario atmosphere at h_asl (m ASL)."""
    T, p = isa(h_asl)
    rh = humidity(h_asl)
    out = []
    for f, w in PistonEngineSignature().spectral_lines(speed_src):
        lvl = lw + 10 * np.log10(w) - 10 * np.log10(4 * np.pi * r * r) - absorption_coefficient(f, T, rh, p) * r
        out.append((f, 1e-12 * 10 ** (lvl / 10)))
    return out


def fmt(x: float) -> str:
    """Range for tables: '—' if zero, metres below 1 km, km above."""
    return "—" if x <= 0 else f"{x / 1000:.2f} km" if x >= 1000 else f"{x:.0f} m"
