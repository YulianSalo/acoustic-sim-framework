"""Paper Fig. 2 (engine fingerprint) and Fig. 10 (model spectrogram at a ground station).

Fig. 2  (a) Spectrum of the target recorded on the flight path, digitised from [3] Fig. 2b
        (data/fig2b_trace.csv; upper envelope, |FFT| units), with the model's shaft-order lines at
        the recording's 5185 rpm (f_shaft 86.4 Hz); model line heights = the digitised amplitudes
        in ``PFW_SHAFT_ORDER_AMPS`` (weights = amp², sum 1).
        (b) Line frequencies vs target airspeed from the model's rpm map (5000–6500 rpm over
        35–42 m/s, clipped), line width ∝ weight; scenario band 39–42 m/s; alias limit c/(2d) of
        the ground-station triangle.
Fig. 10 Model spectrogram at one ground station (5 m AGL, at rest) for a straight pass at 40 m/s,
        200 m AGL, 300 m horizontal miss distance, L_W 111 dB: emission-time geometry
        (``propagation.emission_time``), Doppler (``doppler_shift_ratio``), convective amplification
        (``convective_amplification``, (1 − M_r)^−2), spherical spreading and ISO 9613-1 absorption.
        Free field (no ground effect, terrain, turbulence, wind), lines only (no noise). This is a
        model, not a recording.

[3] Zaritskyi & Ponomarenko (2025), Fig. 2b.

Input:   data/fig2b_trace.csv
Outputs: figures/fig_engine_fingerprint.{png,pdf}, figures/fig_engine_spectrogram.{png,pdf}
Run time ≈ 10 s:
  python paper/fig_engine.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (repository root on sys.path)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import airborne_range_spectral as D  # noqa: E402  (ISA + absorption constants, as range_table.py)
from acoustic_tracking.environment.atmosphere import absorption_coefficient  # noqa: E402
from acoustic_tracking.environment.propagation import (  # noqa: E402
    SOUND_SPEED, convective_amplification, doppler_shift_ratio, emission_time)
from acoustic_tracking.sensing.mic_array import GS_MIC_OFFSETS  # noqa: E402
from acoustic_tracking.sound_source.models.piston_fixed_wing import (  # noqa: E402
    PFW_N_CYL, PFW_SHAFT_ORDER_AMPS, PFW_SHAFT_ORDERS, PistonEngineSignature)

OUT = common.FIGURES
F_SHAFT_REC = 86.4      # Hz, comb spacing of [3] Fig. 2b, 5185 rpm


def gs_alias_hz() -> float:
    p = np.asarray(GS_MIC_OFFSETS, float)[:, :2]
    d = max(np.linalg.norm(p[i] - p[j]) for i in range(len(p)) for j in range(i + 1, len(p)))
    return SOUND_SPEED / (2.0 * d)


def fig_fingerprint() -> None:
    tr = np.loadtxt(common.DATA / "fig2b_trace.csv", delimiter=",")
    eng = PistonEngineSignature()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0, 4.0), gridspec_kw={"width_ratios": [1.35, 1]})
    ax.plot(tr[:, 0], tr[:, 1], color="C0", lw=0.6, label="[3] Fig. 2b, digitised (envelope)")
    for k, (m, a) in enumerate(zip(PFW_SHAFT_ORDERS, PFW_SHAFT_ORDER_AMPS)):
        f = m * F_SHAFT_REC
        ax.plot([f, f], [0, a], color="C3", lw=1.6, label="Model lines (shaft orders), 5185 rpm" if k == 0 else None)
        ax.text(f, a + 150, str(m), ha="center", fontsize=7, color="C3")
    ax.annotate("145 Hz line\n(not a shaft order;\nnot modelled)", xy=(141, 4710), xytext=(220, 6600),
                fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.set_xlim(0, 3000)
    ax.set_ylim(0, 9200)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude ([3] Fig. 2b units, |FFT|)")
    ax.set_title("(a) Recorded spectrum [3] and model lines", fontsize=10)
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.3)
    v = np.linspace(30.0, 50.0, 201)
    w = np.asarray(PFW_SHAFT_ORDER_AMPS, float) ** 2
    w = w / w.sum()
    f_sh = np.array([eng.fundamental(x) for x in v]) / PFW_N_CYL
    for m, wm in zip(PFW_SHAFT_ORDERS, w):
        bx.plot(v, m * f_sh, color="C3", lw=0.6 + 10 * wm)
    bx.axvspan(39.0, 42.0, color="C7", alpha=0.18, label="Scenario target speed 39–42 m s⁻¹")
    fa = gs_alias_hz()
    bx.axhline(fa, color="k", ls="--", lw=1, label=f"GS alias limit c/(2d) = {fa:.0f} Hz")
    bx.set_xlabel("Target airspeed (m s⁻¹)")
    bx.set_ylabel("Line frequency (Hz)")
    bx.set_title("(b) Model lines vs airspeed (rpm map)", fontsize=10)
    bx.text(30.5, 2150, "5000 rpm below 35 m s⁻¹,\n6500 rpm above 42 m s⁻¹ (clipped)", fontsize=7)
    bx.set_ylim(250, 2400)
    bx.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    bx.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_engine_fingerprint.{ext}", dpi=200)
    plt.close(fig)


def fig_spectrogram(lw: float = 111.0, v: float = 40.0, h: float = 200.0, miss: float = 300.0) -> None:
    eng = PistonEngineSignature()
    lines = eng.spectral_lines(v)
    rcv = np.array([0.0, 0.0, 5.0])
    vel = np.array([v, 0.0, 0.0])
    path = lambda t: np.array([v * t, miss, h])  # noqa: E731  closest point at t = 0
    T, p = D.isa(D.GROUND_ASL + 0.5 * h)
    rh = D.humidity(D.GROUND_ASL + 0.5 * h)
    t_rx = np.arange(-60.0, 60.0 + 1e-9, 0.2)
    F = np.zeros((len(lines), len(t_rx)))
    L = np.zeros((len(lines), len(t_rx)))
    for j, t in enumerate(t_rx):
        te = emission_time(path, t, rcv)
        src = path(te)
        r = float(np.linalg.norm(src - rcv))
        dop = doppler_shift_ratio(vel, np.zeros(3), src, rcv)
        amp = convective_amplification(vel, src, rcv)
        for i, (f, wgt) in enumerate(lines):
            F[i, j] = f * dop
            L[i, j] = (lw + 10 * math.log10(wgt) - 10 * math.log10(4 * math.pi * r * r)
                       - absorption_coefficient(f, T, rh, p) * r + 10 * math.log10(amp))
    from matplotlib.collections import LineCollection
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    norm = plt.Normalize(L.max() - 35, L.max())
    for i in range(len(lines)):
        pts = np.c_[t_rx, F[i]].reshape(-1, 1, 2)
        lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap="magma", norm=norm, lw=2.2)
        lc.set_array(0.5 * (L[i, :-1] + L[i, 1:]))
        ax.add_collection(lc)
    ax.set_xlim(t_rx[0], t_rx[-1])
    ax.set_ylim(250, 2400)
    ax.set_facecolor("black")
    cb = fig.colorbar(lc, ax=ax)
    S = L
    cb.set_label("Line level (dB re 10⁻¹² W m⁻²)")
    ax.set_xlabel("Reception time relative to the closest point of the path (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"Model: L_W {lw:.0f} dB, {v:.0f} m s⁻¹, {h:.0f} m AGL, miss distance {miss:.0f} m, "
                 "free field, no noise", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_engine_spectrogram.{ext}", dpi=200)
    plt.close(fig)
    i0 = int(np.argmin(np.abs(t_rx + 60))); i1 = len(t_rx) - 1
    print(f"Spectrogram: order-6 line {lines[1][0]:.1f} Hz emitted; level range {np.nanmin(S):.1f}–{np.nanmax(S):.1f} dB; "
          f"Doppler ratio at t=-60 / +60 s: "
          f"{doppler_shift_ratio(vel, np.zeros(3), path(emission_time(path, t_rx[i0], rcv)), rcv):.3f} / "
          f"{doppler_shift_ratio(vel, np.zeros(3), path(emission_time(path, t_rx[i1], rcv)), rcv):.3f}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_fingerprint()
    fig_spectrogram()
    print(f"GS alias limit {gs_alias_hz():.1f} Hz; figures written to {OUT}")


if __name__ == "__main__":
    main()
