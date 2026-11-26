"""Airborne-array range at the 12 dB per-line gate (free field), for several noise factors.

Range = the largest free-field distance at which the onboard bearing passes the gate of the
simulation (terrain_uav_poc/simulation.py): 10·lg(N·Σ s_n) ≥ 12 dB, with s_n the per-line SNR per
microphone in a 5 Hz bin (``noise_spectrum.line_snr_db``) and N = τ_int · 5 Hz snapshots. The gate
comes from a Monte Carlo of the beamformer (onboard_gate.py), so the array gain is already in it.

Propagation (``airborne_range_spectral.lines_at``): spherical spreading + ISO 9613-1 absorption at
175 m AGL, source lines of PistonEngineSignature at 40 m/s. Free field: no ground effect, terrain,
directivity, Doppler or turbulence. Noise: NoiseSpectrumModel at the follower airspeed, wind 5 m/s.

Factors (NoiseSpectrumModel arguments):
- ANC on the broadband rotor residue: 5 dB main value (tones 7–10 dB, broadband about 0 dB:
  Steiner et al. 2026, Bi et al. 2025), 15 dB and 0 dB as sensitivity
- lift rotors stopped                     ≡  rotor term removed (noise_cancellation_db = 300)
- windscreen                              ≡  windscreen_reduction_db (flow noise only)
- wing noise ±10 dB                       ≡  wing_aero_ref_spl 52 / 62 / 72 dB at 20 m/s

Paper: range factors in Sec. 8.2 (0.3–2.9 for ±10 dB rotor residue or wing anchor; windscreen
< 2 %). ``gate_range`` is also used by fig_range.py and noise_calibration.py.

Output: markdown tables on stdout (reference copy: results/range_table.out). Run time ≈ 10 s.
  python paper/range_table.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401  (repository root on sys.path)

from airborne_range_spectral import WIND, fmt, lines_at  # noqa: E402
from acoustic_tracking.sensing.noise_spectrum import NoiseSpectrumModel, line_snr_db  # noqa: E402

GATE_DB = 12.0
BIN_HZ = 5.0
SPEEDS = (20.0, 40.0, 60.0, 80.0, 100.0, 120.0)   # scenario follower: 80-120 m/s (setup_scenario)
LWS = (111.0, 120.0, 130.0)
ANC_MAIN = 5.0
ROTORS = (("on, ANC 15 dB", 15.0), ("on, ANC 5 dB (main)", ANC_MAIN),
          ("on, ANC 0 dB", 0.0), ("stopped", 300.0))


def gate_range(model: NoiseSpectrumModel, v: float, lw: float, tau: float) -> float:
    n = max(1, int(round(tau * BIN_HZ)))
    psd = lambda f: model.psd(f, v, WIND)["total"]  # noqa: E731
    margin = lambda r: (line_snr_db(lines_at(r, lw), psd, BIN_HZ)["combined"]  # noqa: E731
                        + 10 * np.log10(n) - GATE_DB)
    lo, hi = 1.0, 2e4
    if margin(lo) < 0:
        return 0.0
    if margin(hi) >= 0:
        return hi
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if margin(mid) >= 0 else (lo, mid)
    return lo


def table(title: str, rows) -> None:
    print(f"\n### {title}\n")
    print("| L_W | Case | " + " | ".join(f"{v:.0f} m/s" for v in SPEEDS) + " |")
    print("|---|---|" + "---|" * len(SPEEDS))
    for lw, name, model, tau in rows:
        cells = [fmt(gate_range(model, v, lw, tau)) for v in SPEEDS]
        print(f"| {lw:.0f} dB | {name} | " + " | ".join(cells) + " |")


def main() -> None:
    print(f"Gate: 10·lg(N·Σ s_n) ≥ {GATE_DB:.0f} dB, {BIN_HZ:.0f} Hz bins, N = τ_int·{BIN_HZ:.0f}. "
          "Free field. Range in m or km; '—' = never passes.")
    table("A. Rotor state and residue level (τ_int 0.2 s, N = 1; windscreen 6 dB)",
          [(lw, name, NoiseSpectrumModel(noise_cancellation_db=anc), 0.2)
           for lw in LWS for name, anc in ROTORS])
    table("B. Integration time (windscreen 6 dB)",
          [(lw, f"{rot}, τ {tau:g} s (N {int(round(tau * BIN_HZ))})",
            NoiseSpectrumModel(noise_cancellation_db=anc), tau)
           for lw in LWS for rot, anc in (("rotors on, ANC 5 dB", ANC_MAIN), ("stopped", 300.0))
           for tau in (0.2, 1.0, 2.0)])
    table("C. Windscreen (rotors stopped, τ_int 0.2 s)",
          [(lw, f"windscreen {ws:.0f} dB",
            NoiseSpectrumModel(noise_cancellation_db=300.0, windscreen_reduction_db=ws), 0.2)
           for lw in LWS for ws in (6.0, 12.0, 18.0)])
    table("E. Wing trailing-edge noise calibration ±10 dB (rotors stopped, τ_int 0.2 s)",
          [(lw, f"wing {ref:.0f} dB at 20 m/s",
            NoiseSpectrumModel(noise_cancellation_db=300.0, wing_aero_ref_spl=ref), 0.2)
           for lw in LWS for ref in (52.0, 62.0, 72.0)])
    # Noise budget at the strongest line, to explain the tables
    print("\n### D. Noise share at 520 Hz (per-Hz PSD), rotors on, ANC 5 dB\n")
    print("| Airspeed | rotor | wing | flow | ambient |")
    print("|---|---|---|---|---|")
    m = NoiseSpectrumModel(noise_cancellation_db=ANC_MAIN)
    for v in SPEEDS:
        p = m.psd(np.array([520.0]), v, WIND)
        tot = p["total"][0]
        print(f"| {v:.0f} m/s | " + " | ".join(f"{100 * p[c][0] / tot:.0f} %"
                                                for c in ("rotor", "wing", "flow", "ambient")) + " |")
    print("\n### F. Noise share at 520 Hz (per-Hz PSD), rotors stopped\n")
    print("| Airspeed | wing | flow | ambient |")
    print("|---|---|---|---|")
    m = NoiseSpectrumModel(noise_cancellation_db=300.0)
    for v in SPEEDS:
        p = m.psd(np.array([520.0]), v, WIND)
        tot = p["total"][0]
        print(f"| {v:.0f} m/s | " + " | ".join(f"{100 * p[c][0] / tot:.0f} %"
                                                for c in ("wing", "flow", "ambient")) + " |")


if __name__ == "__main__":
    main()
