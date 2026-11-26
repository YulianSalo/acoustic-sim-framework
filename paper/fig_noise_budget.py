"""Paper Table "budget" (per-line noise budget), Fig. 7 (noise budget) and Fig. 6 (CRB).

Same conventions as range_table.py: free field (spherical spreading + ISO 9613-1 absorption at
175 m AGL, ``airborne_range_spectral.lines_at``), source PistonEngineSignature lines at 40 m/s,
wind 5 m/s, NoiseSpectrumModel (SimConfig defaults) with ANC 5 dB (main value), 5 Hz bin,
τ_int 0.2 s (N = 1), per-line gate 10·lg(N·Σ s_n) ≥ 12 dB, onboard σ from ``detection.doa_crb``
(coloured noise, pyramid, az = el = 0), ground-station σ from ``detection.doa_sigma_crb``
(triangle, white noise). Levels in dB re 1e-12 W/m² (≈ SPL re 20 µPa within 0.1 dB).

Outputs: figures/table2_budget.md (also printed), figures/fig4_noise_budget.{png,pdf} (paper
Fig. 7), figures/fig5_crb.{png,pdf} (paper Fig. 6). Run time ≈ 10 s:
  python paper/fig_noise_budget.py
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

from airborne_range_spectral import WIND, lines_at  # noqa: E402
from acoustic_tracking.sensing.detection import doa_crb, doa_sigma_crb  # noqa: E402
from acoustic_tracking.sensing.mic_array import GS_MIC_OFFSETS, MIC_ARM, array_offsets  # noqa: E402
from acoustic_tracking.sensing.noise_spectrum import NoiseSpectrumModel, line_snr_db  # noqa: E402

OUT = common.FIGURES
ANC_MAIN, ANC_OPT = 5.0, 15.0
BIN_HZ, N_SNAP, GATE_DB = 5.0, 1.0, 12.0
V_FOLLOW = 80.0                       # m/s, lower end of the scenario follower speed
OFFS = array_offsets(MIC_ARM, 0.2)    # 5-mic pyramid, centre 0.2 m above the outer square
COMP = (("rotor", "Rotor residue (ANC 5 dB)"), ("wing", "Wing trailing edge"),
        ("flow", "Flow (6 dB screen)"), ("ambient", "Ambient (wind 5 m/s)"), ("mic", "Mic self-noise (−11 dB, below axis)"))


def db(x):
    """Intensity (W/m²) → dB re 1e-12 W/m²."""
    return 10.0 * np.log10(np.maximum(np.asarray(x, float), 1e-300) / 1e-12)


def model(anc=ANC_MAIN, stopped=False):
    return NoiseSpectrumModel(noise_cancellation_db=anc, lift_rotors_stopped=stopped)


def budget(m: NoiseSpectrumModel, v: float, r: float, lw: float) -> dict:
    lines = lines_at(r, lw)
    s = line_snr_db(lines, lambda f: m.psd(f, v, WIND)["total"], BIN_HZ)
    k = int(np.argmax(s["snr_lin"]))
    f_k = float(s["f"][k])
    p = m.psd(np.array([f_k]), v, WIND)
    covs = [m.covariance(f, v, WIND, OFFS, BIN_HZ) for f in s["f"]]
    gam = [q / (np.real(np.trace(q)) / len(OFFS)) for q in covs]
    eff = s["combined"] + 10 * math.log10(N_SNAP)
    s_az, s_el = doa_crb(s["snr_lin"], s["f"], gam, OFFS, 0.0, 0.0, n_snap=N_SNAP)
    return dict(f=f_k, line_db=float(db(lines[k][1])), noise={c: float(db(p[c][0] * BIN_HZ)) for c, _ in COMP},
                total=float(db(p["total"][0] * BIN_HZ)), best=s["best"], eff=eff, n_lines=len(lines),
                gate=eff >= GATE_DB, s_az=math.degrees(s_az), s_el=math.degrees(s_el))


def table2() -> str:
    cols = [(111.0, 100.0), (130.0, 100.0), (130.0, 200.0), (130.0, 500.0)]
    on = [budget(model(), V_FOLLOW, r, lw) for lw, r in cols]
    opt = [budget(model(ANC_OPT), V_FOLLOW, r, lw) for lw, r in cols]
    stp = [budget(model(stopped=True), V_FOLLOW, r, lw) for lw, r in cols]
    hdr = " | ".join(f"L_W {lw:.0f} dB, {r:.0f} m" for lw, r in cols)
    out = [f"Table 2. Per-line signal and noise budget at the airborne array, follower at {V_FOLLOW:.0f} m/s, "
           f"strongest line, {BIN_HZ:.0f} Hz bin, τ_int 0.2 s (N = 1), free field, rotors on with ANC 5 dB "
           f"unless noted. Levels in dB re 10⁻¹² W m⁻² per bin.\n",
           f"| Quantity | {hdr} |", "|---|" + "---|" * len(cols)]
    row = lambda name, vals: out.append(f"| {name} | " + " | ".join(vals) + " |")  # noqa: E731
    row("Strongest line (by SNR)", [f"{b['f']:.0f} Hz" for b in on])
    row("Line level at the array", [f"{b['line_db']:.1f}" for b in on])
    for c, lab in COMP:
        row(f"Noise: {lab}", [f"{b['noise'][c]:.1f}" for b in on])
    row("Noise: total in the bin", [f"{b['total']:.1f}" for b in on])
    row("SNR, strongest line", [f"{b['best']:+.1f} dB" for b in on])
    row(f"Combined SNR 10·lg(N·Σ s_n), {on[0]['n_lines']} lines", [f"{b['eff']:+.1f} dB" for b in on])
    row(f"Passes the {GATE_DB:.0f} dB gate", ["yes" if b["gate"] else "no" for b in on])
    row("σ_az / σ_el (CRB, el = 0)", [f"{b['s_az']:.1f}° / {b['s_el']:.1f}°" if b["gate"] else "— (below gate)" for b in on])
    row("Combined SNR, ANC 15 dB (optimistic)", [f"{b['eff']:+.1f} dB" for b in opt])
    row("Combined SNR, lift rotors stopped", [f"{b['eff']:+.1f} dB" for b in stp])
    row("σ_az, lift rotors stopped", [f"{b['s_az']:.1f}°" if b["gate"] else "— (below gate)" for b in stp])
    return "\n".join(out) + "\n"


def fig4() -> None:
    v = np.linspace(20.0, 120.0, 101)
    f0 = budget(model(), V_FOLLOW, 200.0, 130.0)["f"]   # strongest line (shaft order 6, 607 Hz)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0, 4.6))
    sty = {"rotor": ("C0", "-"), "wing": ("C1", "-"), "flow": ("C2", "-"), "ambient": ("C7", "-"), "mic": ("C5", ":")}
    m, mo, ms = model(), model(ANC_OPT), model(stopped=True)
    for c, lab in COMP:
        y = [db(m.psd(np.array([f0]), x, WIND)[c][0] * BIN_HZ) for x in v]
        ax.plot(v, y, color=sty[c][0], ls=sty[c][1], label=lab)
    ax.plot(v, [db(mo.psd(np.array([f0]), x, WIND)["rotor"][0] * BIN_HZ) for x in v], color="C0", ls="--",
            lw=1, label="Rotor residue (ANC 15 dB)")
    ax.plot(v, [db(m.psd(np.array([f0]), x, WIND)["total"][0] * BIN_HZ) for x in v], "k-", lw=2, label="Total, rotors on")
    ax.plot(v, [db(ms.psd(np.array([f0]), x, WIND)["total"][0] * BIN_HZ) for x in v], "k--", lw=1.5,
            label="Total, rotors stopped")
    for r, lw_src, ls in ((100.0, 130.0, "-"), (200.0, 130.0, "-."), (500.0, 130.0, ":")):
        lvl = [db(i) for f, i in lines_at(r, lw_src) if abs(f - f0) < 1.0]
        if lvl:
            ax.axhline(lvl[0], color="C3", ls=ls, lw=1, label=f"{f0:.0f} Hz line, L_W {lw_src:.0f} dB, {r:.0f} m")
    ax.set_xlabel("Follower airspeed (m s⁻¹)")
    ax.set_ylabel(f"Level in a {BIN_HZ:.0f} Hz bin at {f0:.0f} Hz (dB re 10⁻¹² W m⁻²)")
    ax.set_title("(a) Noise at the strongest line vs airspeed", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_ylim(10.0, 80.0)
    f = np.linspace(300.0, 2400.0, 600)
    p = m.psd(f, V_FOLLOW, WIND)
    for c, lab in COMP:
        bx.plot(f, db(p[c] * BIN_HZ), color=sty[c][0], ls=sty[c][1], label=lab)
    bx.plot(f, db(p["total"] * BIN_HZ), "k-", lw=2, label="Total, rotors on")
    bx.plot(f, db(ms.psd(f, V_FOLLOW, WIND)["total"] * BIN_HZ), "k--", lw=1.5, label="Total, rotors stopped")
    for r, mk in ((200.0, "o"), (500.0, "s")):
        ln = lines_at(r, 130.0)
        bx.plot([x for x, _ in ln], [db(i) for _, i in ln], mk, color="C3", ms=4, ls="none",
                label=f"Engine lines, L_W 130 dB, {r:.0f} m")
    bx.set_xlabel("Frequency (Hz)")
    bx.set_ylabel(f"Level in a {BIN_HZ:.0f} Hz bin (dB re 10⁻¹² W m⁻²)")
    bx.set_title(f"(b) Spectrum at {V_FOLLOW:.0f} m s⁻¹ with the engine lines", fontsize=10)
    bx.grid(alpha=0.3)
    bx.set_ylim(10.0, 80.0)
    h, lab = [], []
    for axis in (ax, bx):
        for hh, ll in zip(*axis.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh); lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig4_noise_budget.{ext}", dpi=200)
    plt.close(fig)


def fig5() -> None:
    m = model()
    base = line_snr_db(lines_at(200.0, 130.0), lambda f: m.psd(f, V_FOLLOW, WIND)["total"], BIN_HZ)
    shape = base["snr_lin"] / base["snr_lin"].sum()          # relative line SNRs, fixed shape
    covs = [m.covariance(f, V_FOLLOW, WIND, OFFS, BIN_HZ) for f in base["f"]]
    gam = [q / (np.real(np.trace(q)) / len(OFFS)) for q in covs]
    white = [np.eye(len(OFFS))] * len(base["f"])
    x = np.linspace(-5.0, 40.0, 181)
    cap = dict(sigma_min_deg=0.0, sigma_max_deg=90.0, min_array_snr=0.0)
    az_c, el_c, az_w, gs = [], [], [], []
    for xd in x:
        s = shape * 10 ** (xd / 10) / N_SNAP
        a, e = doa_crb(s, base["f"], gam, OFFS, 0.0, 0.0, n_snap=N_SNAP, **cap)
        aw, _ = doa_crb(s, base["f"], white, OFFS, 0.0, 0.0, n_snap=N_SNAP, **cap)
        az_c.append(math.degrees(a)); el_c.append(math.degrees(e)); az_w.append(math.degrees(aw))
        gs.append(math.degrees(doa_sigma_crb(s, base["f"], GS_MIC_OFFSETS, n_snap=N_SNAP, **cap)))
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    ax.semilogy(x, az_c, "C0-", lw=2, label="Airborne pyramid σ_az (rotor coherence, ANC 5 dB)")
    ax.semilogy(x, el_c, "C0--", label="Airborne pyramid σ_el")
    ax.semilogy(x, az_w, "C0:", label="Airborne pyramid σ_az, white noise")
    ax.semilogy(x, gs, "C2-", label="GS triangle σ_az (white noise)")
    ax.axvline(GATE_DB, color="k", ls="--", lw=1)
    ax.text(GATE_DB + 0.4, 0.13, f"{GATE_DB:.0f} dB gate", fontsize=8)
    ax.axhline(0.5, color="C7", ls=":", lw=1)
    ax.text(-4.5, 0.55, "0.5° floor (simulation)", fontsize=8, color="C7")
    ax.axvspan(x[0], GATE_DB, color="C7", alpha=0.12)
    ax.set_xlabel("Effective per-line SNR 10·lg(N·Σ s_n) (dB)")
    ax.set_ylabel("Bearing std, CRB (deg)")
    ax.set_ylim(0.1, 90.0)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig5_crb.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = table2()
    (OUT / "table2_budget.md").write_text(t)
    print(t)
    fig4()
    fig5()
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
