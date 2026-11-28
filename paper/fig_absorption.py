"""Paper Fig. 9: atmospheric absorption and the received engine lines vs distance.

(a) ISO 9613-1 absorption coefficient α(f) (``atmosphere.absorption_coefficient``) at 500 m ASL
    (ISA: 11.8 °C, scenario humidity profile 47 % RH) and at 30 / 80 % RH; shaded: engine-line band
    at 39–42 m/s (390–1950 Hz).
(b) Received level of each engine line in free field (spreading + absorption, ``lines_at`` at the
    same 500 m ASL and scenario humidity as (a); L_W 111 dB, 40 m/s lines) against distance, with the noise in one 5 Hz bin at 607 Hz:
    ground station (pink ambient, wind at 5 m, 15 dB windscreen on the wind part) and airborne
    array at 80 m/s (rotors on, ANC 5 dB; rotors stopped).

Output: figures/fig6_absorption.{png,pdf}; prints the noise per bin and line levels at 0.5–4 km.
Run time ≈ 5 s:
  python paper/fig_absorption.py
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

from airborne_range_spectral import lines_at  # noqa: E402
from acoustic_tracking.environment.atmosphere import AtmosphericProfile, absorption_coefficient  # noqa: E402
from acoustic_tracking.sensing.mic_array import screened_ambient_spl, spl_to_intensity  # noqa: E402
from acoustic_tracking.sensing.noise_spectrum import NoiseSpectrumModel, pink_psd  # noqa: E402
from acoustic_tracking.sound_source.models.piston_fixed_wing import PFW_SHAFT_ORDERS  # noqa: E402

OUT = common.FIGURES
BIN = 5.0


def db(i):
    return 10 * np.log10(np.maximum(i, 1e-30) / 1e-12)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.3))
    at = AtmosphericProfile()
    z = 500.0
    T, p, rh0 = at.temperature(z), at.pressure(z), at.humidity(z)
    f = np.logspace(np.log10(100), np.log10(4000), 300)
    for rh, ls in ((30.0, ":"), (rh0, "-"), (80.0, "--")):
        ax.plot(f, [1000 * absorption_coefficient(x, T, rh, p) for x in f], color="C0", ls=ls,
                label=f"RH {rh:.0f} %" + (" (scenario profile)" if rh == rh0 else ""))
    ax.axvspan(390, 1950, color="C1", alpha=0.12, lw=0, label="engine lines, 39–42 m s⁻¹")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency, Hz")
    ax.set_ylabel("Absorption coefficient α, dB km⁻¹")
    ax.set_title(f"(a) ISO 9613-1 at {z:.0f} m ASL ({T - 273.15:.1f} °C, {p:.1f} kPa)", fontsize=10)
    ax.grid(True, which="both", lw=0.3, alpha=0.5)
    ax.legend(fontsize=7)

    r = np.logspace(np.log10(100), np.log10(8000), 120)
    lv = np.array([[db(i) for _, i in lines_at(x, 111.0, h_asl=z)] for x in r])      # (R, L)
    fr = [fq for fq, _ in lines_at(1000.0, 111.0, h_asl=z)]
    cmap = plt.get_cmap("viridis")
    for k, (m, fq) in enumerate(zip(PFW_SHAFT_ORDERS, fr)):
        bx.plot(r / 1000, lv[:, k], color=cmap(k / (len(fr) - 1)), lw=1,
                label=f"m = {m} ({fq:.0f} Hz)")
    gs_i = spl_to_intensity(screened_ambient_spl(at.wind_speed(5.0), 15.0))
    n_gs = db(pink_psd(np.array([607.0]), gs_i)[0] * BIN)
    n_on = db(NoiseSpectrumModel(noise_cancellation_db=5.0).psd(np.array([607.0]), 80.0, at.wind_speed(175.0))["total"][0] * BIN)
    n_st = db(NoiseSpectrumModel(lift_rotors_stopped=True).psd(np.array([607.0]), 80.0, at.wind_speed(175.0))["total"][0] * BIN)
    for y, lab, ls in ((n_gs, "noise, ground station", "-"), (n_on, "noise, airborne 80 m s⁻¹, rotors on (ANC 5 dB)", "--"),
                       (n_st, "noise, airborne 80 m s⁻¹, rotors stopped", ":")):
        bx.axhline(y, color="k", ls=ls, lw=1)
        bx.text(0.105, y + 1, lab, fontsize=6.5)
    bx.set_xscale("log")
    bx.set_xlabel("Distance, km")
    bx.set_ylabel("Level in a 5 Hz bin, dB re 10⁻¹² W m⁻²")
    bx.set_title("(b) Received engine lines, L_W 111 dB, free field", fontsize=10)
    bx.grid(True, which="both", lw=0.3, alpha=0.5)
    bx.legend(fontsize=6, ncol=2, loc="lower left")
    bx.set_ylim(-10, 80)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig6_absorption.{ext}", dpi=200)
    print(f"500 m ASL: T {T - 273.15:.1f} C, RH {rh0:.0f} %; noise per bin at 607 Hz: GS {n_gs:.1f}, "
          f"airborne on {n_on:.1f}, stopped {n_st:.1f} dB")
    for x in (500, 1000, 2000, 4000):
        lv1 = [db(i) for _, i in lines_at(float(x), 111.0, h_asl=z)]
        k = int(np.argmax(lv1))
        print(f"{x} m: strongest line m={PFW_SHAFT_ORDERS[k]} {lv1[k]:.1f} dB; order 4 {lv1[0]:.1f}, order 18 {lv1[-1]:.1f}")


if __name__ == "__main__":
    main()
