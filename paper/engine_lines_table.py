"""Paper Table "lines": engine lines of the target model.

From ``piston_fixed_wing``: shaft orders ``PFW_SHAFT_ORDERS``, relative amplitudes
``PFW_SHAFT_ORDER_AMPS`` (digitised from [6] Fig. 2b), weights w_m = a_m² / Σ a_k², line
frequencies at the recording's 5185 rpm (f_shaft 86.4 Hz) and from
``PistonEngineSignature.spectral_lines`` at the limits of the scenario target speed (39 / 42 m/s).

[6] Zaritskyi & Ponomarenko (2025), Fig. 2b.

Output: markdown table on stdout. Run time < 1 s:
  python paper/engine_lines_table.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401  (repository root on sys.path)

from acoustic_tracking.sound_source.models.piston_fixed_wing import (  # noqa: E402
    PFW_SHAFT_ORDER_AMPS, PFW_SHAFT_ORDERS, PistonEngineSignature)

F_SHAFT_REC = 5185.0 / 60.0   # Hz, shaft frequency of the recording (5185 rpm, comb spacing 86.4 Hz)
V_LO, V_HI = 39.0, 42.0  # m/s, scenario target speed range


def main() -> None:
    amps = np.asarray(PFW_SHAFT_ORDER_AMPS, float)
    w = amps ** 2 / np.sum(amps ** 2)
    ref = amps[list(PFW_SHAFT_ORDERS).index(6)]
    eng = PistonEngineSignature()
    lo = [f for f, _ in eng.spectral_lines(V_LO)]
    hi = [f for f, _ in eng.spectral_lines(V_HI)]
    print("| Order m | f_m at 5185 r/min (Hz) | f_m at 39 / 42 m/s (Hz) | Relative amplitude | "
          "Level (dB re order 6) | Weight w_m |")
    print("|---|---|---|---|---|---|")
    for k, m in enumerate(PFW_SHAFT_ORDERS):
        lvl = 20 * math.log10(amps[k] / ref)
        print(f"| {m} | {m * F_SHAFT_REC:.0f} | {lo[k]:.0f} / {hi[k]:.0f} | {amps[k] / ref:.2f} | "
              f"{lvl:+.1f} | {w[k]:.3f} |")
    print(f"\n{len(PFW_SHAFT_ORDERS)} lines; weights sum to {w.sum():.3f}.")


if __name__ == "__main__":
    main()
