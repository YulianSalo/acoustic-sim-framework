"""Paper Fig. 8: airborne-array gate range vs tracking-UAV airspeed and source level.

Same model and gate as range_table.py (imported, so the numbers agree with range_table.py):
free field (spherical spreading + ISO 9613-1 absorption at 175 m AGL), PistonEngineSignature lines
at 40 m/s, wind 5 m/s, NoiseSpectrumModel, 5 Hz bin, gate 10·lg(N·Σ s_n) ≥ 12 dB.

(a) τ_int 0.2 s (N = 1): L_W 111 / 120 / 130 dB; lift rotors on with ANC 5 dB (main; band = ANC
    0–15 dB) and lift rotors stopped. Grey span: scenario follower speed 80–120 m/s.
(b) L_W 130 dB: τ_int 0.2 / 1 / 2 s for both rotor states (τ > 0.2 s is optimistic: no motion
    smear or Doppler drift in the model).

Also writes the range table behind the text of Sec. 8.2 (including the range ratio 60 vs 80 m/s).

Outputs: figures/fig_range.{png,pdf}, figures/fig_range.md. Run time ≈ 1 min:
  python paper/fig_range.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (repository root on sys.path)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from range_table import ANC_MAIN, gate_range  # noqa: E402
from airborne_range_spectral import fmt  # noqa: E402
from acoustic_tracking.sensing.noise_spectrum import NoiseSpectrumModel  # noqa: E402

OUT = common.FIGURES
V = np.arange(20.0, 120.01, 5.0)
LWS = ((111.0, "C0"), (120.0, "C1"), (130.0, "C3"))
STOPPED = 300.0   # noise_cancellation_db that removes the rotor term (as range_table.py)


def curve(anc: float, lw: float, tau: float) -> np.ndarray:
    m = NoiseSpectrumModel(noise_cancellation_db=anc)
    return np.array([gate_range(m, v, lw, tau) for v in V])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0, 4.4), sharey=True)
    rows = []
    for lw, col in LWS:
        on = curve(ANC_MAIN, lw, 0.2)
        lo, hi = curve(0.0, lw, 0.2), curve(15.0, lw, 0.2)
        st = curve(STOPPED, lw, 0.2)
        ax.fill_between(V, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(V, on, color=col, ls="--", label=f"L_W {lw:.0f} dB, rotors on (ANC 5 dB; band 0–15 dB)")
        ax.plot(V, st, color=col, ls="-", label=f"L_W {lw:.0f} dB, rotors stopped")
        rows += [(lw, "rotors on, ANC 5 dB", on), (lw, "rotors stopped", st)]
    for tau, ls in ((0.2, "-"), (1.0, "--"), (2.0, ":")):
        n = int(round(tau * 5))
        bx.plot(V, curve(STOPPED, 130.0, tau), color="C3", ls=ls, label=f"rotors stopped, τ {tau:g} s (N {n})")
        bx.plot(V, curve(ANC_MAIN, 130.0, tau), color="C2", ls=ls, label=f"rotors on, ANC 5 dB, τ {tau:g} s (N {n})")
    for a, title in ((ax, "(a) τ_int 0.2 s: source level and rotor state"),
                     (bx, "(b) L_W 130 dB: integration time")):
        a.axvspan(80, 120, color="C7", alpha=0.12, lw=0)
        a.set_yscale("log")
        a.set_ylim(3, 5000)
        a.set_xlim(V[0], V[-1])
        a.set_xlabel("Tracking-UAV airspeed, m s⁻¹")
        a.set_title(title, fontsize=10)
        a.grid(True, which="both", lw=0.3, alpha=0.5)
        a.legend(fontsize=6.5, loc="upper right")
    ax.text(82, 4, "scenario\nspeeds", fontsize=7, color="C7")
    ax.set_ylabel("Range at the 12 dB per-line gate, m (free field)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_range.{ext}", dpi=200)

    pick = [20, 40, 60, 80, 100, 120]
    idx = [int(np.where(V == p)[0][0]) for p in pick]
    md = ["# Airborne gate range vs airspeed (figure data, τ_int 0.2 s)\n",
          "| L_W | Case | " + " | ".join(f"{p} m/s" for p in pick) + " | 60 / 80 m/s |",
          "|---|---|" + "---|" * (len(pick) + 1)]
    for lw, name, r in rows:
        i60, i80 = idx[2], idx[3]
        md.append(f"| {lw:.0f} dB | {name} | " + " | ".join(fmt(r[i]) for i in idx)
                  + f" | ×{r[i60] / r[i80]:.2f} |")
    (OUT / "fig_range.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
