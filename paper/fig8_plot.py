"""Plot step of fig8_mc.py (paper Fig. 11). Reads results/fig8/<case>_s<seed>.npz.

(a) GS tracker, L_W 111 dB: horizontal error vs time, median and p10–p90 over seeds; median filter
    std sqrt(trace P); median snapshot-fix error for reference.
(b) Onboard EKF, L_W 130 dB, lift rotors stopped: 3-D error (solid) and filter std (dashed) per
    seed while the EKF runs; ticks under the axis = steps without line of sight (airborne pair).
(c) As (b), rotors on (ANC 5 dB).
Also writes figures/fig8.md (per-seed summary). Called by fig8_mc.py (plot step); not run directly.
"""
from __future__ import annotations

from pathlib import Path

import warnings

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WARMUP_S = 10.0
warnings.filterwarnings("ignore", "All-NaN slice")


def load(data: Path, case: str, seeds):
    out = {}
    for s in seeds:
        p = data / f"{case}_s{s}.npz"
        if p.exists():
            out[s] = dict(np.load(p))
    return out


def gs_panel(ax, runs):
    t_grid = np.arange(0.0, 120.01, 1.0)
    err, std = [], []
    for r in runs.values():
        t = r["times"]
        e = np.asarray(r["gs_track_err_log"], float)
        cov = np.asarray(r["gs_track_cov_log"], float)
        sd = np.sqrt(np.trace(cov, axis1=1, axis2=2)) if cov.size else np.full_like(e, np.nan)
        sd = np.where(np.isfinite(e), sd, np.nan)
        err.append(np.interp(t_grid, t, e, left=np.nan, right=np.nan))
        std.append(np.interp(t_grid, t, sd, left=np.nan, right=np.nan))
    err, std = np.array(err), np.array(std)
    with np.errstate(all="ignore"):
        med = np.nanmedian(err, axis=0)
        p10, p90 = np.nanpercentile(err, 10, axis=0), np.nanpercentile(err, 90, axis=0)
        n = np.sum(np.isfinite(err), axis=0)
    ok = n >= 3
    ax.fill_between(t_grid[ok], p10[ok], p90[ok], color="C0", alpha=0.2, lw=0, label="tracker error, p10–p90")
    ax.plot(t_grid[ok], med[ok], color="C0", label="tracker error, median")
    with np.errstate(all="ignore"):
        ax.plot(t_grid[ok], np.nanmedian(std, axis=0)[ok], color="C0", ls="--", label="tracker std √tr P, median")
    snap = []
    for r in runs.values():
        e = np.asarray(r.get("gs_triang_error_log", np.array([])), float) if "gs_triang_error_log" in r else None
        if e is not None and e.size:
            snap.append(np.interp(t_grid, r["times"], e, left=np.nan, right=np.nan))
    if snap:
        with np.errstate(all="ignore"):
            ax.plot(t_grid[ok], np.nanmedian(np.array(snap), axis=0)[ok], color="C7", lw=0.8,
                    label="snapshot fix, median")
    ax.axvline(WARMUP_S, color="k", lw=0.6, ls=":")
    ax.set_ylim(0, 400)
    ax.set_ylabel("Horizontal position error, m")
    ax.legend(fontsize=6.5, loc="upper right")
    m_all = err[:, t_grid >= WARMUP_S]
    return int(n.max()), float(np.nanmedian(m_all)), float(np.nanpercentile(m_all, 90))


def ekf_panel(ax, runs):
    rows = []
    k = 0
    for s, r in sorted(runs.items()):
        m = min(len(r["times"]), len(r["ekf_err_log"]))       # EKF log is one short if the run stops early
        t = r["times"][:m]
        e = np.asarray(r["ekf_err_log"], float)[:m]
        sd = np.asarray(r["ekf_std_log"], float)[:m]
        on = np.isfinite(e) & (e > 0)
        if not on.any():
            rows.append((s, 0, np.nan, np.nan, np.nan))
            continue
        col = f"C{k % 10}"
        k += 1
        ax.plot(t, np.where(on, e, np.nan), color=col, lw=1.0, label=f"seed {s}")
        ax.plot(t, np.where(on, sd, np.nan), color=col, lw=0.8, ls="--")
        ax.plot(t[-1], 1.3, "v", color=col, ms=5)          # run end (rendezvous stop or 120 s)
        d = np.asarray(r["dist_log"], float)[: len(t)]
        rows.append((s, int(on.sum()), float(np.median(e[on])), float(np.median(sd[on])),
                     float(np.median(d[on]))))
    ax.set_yscale("log")
    ax.set_ylim(1, 3000)
    ax.set_ylabel("3-D position error (—) / std (- -), m")
    if k:
        ax.legend(fontsize=6.5, loc="upper right", ncol=2)
    return rows


def plot(data: Path, out: Path, seeds) -> None:
    gs = load(data, "gs_111", seeds)
    st = load(data, "air_130_stop", seeds)
    on = load(data, "air_130_on", seeds)
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.3))
    n_gs, med, p90 = gs_panel(axs[0], gs)
    axs[0].set_title(f"(a) GS tracker, L_W 111 dB ({len(gs)} runs)", fontsize=10)
    r_st = ekf_panel(axs[1], st)
    axs[1].set_title(f"(b) Onboard EKF, 130 dB, rotors stopped ({sum(1 for x in r_st if x[1])}/{len(st)} runs)",
                     fontsize=10)
    r_on = ekf_panel(axs[2], on)
    axs[2].set_title(f"(c) Onboard EKF, 130 dB, rotors on, ANC 5 dB ({sum(1 for x in r_on if x[1])}/{len(on)} runs)",
                     fontsize=10)
    for a in axs:
        a.set_xlabel("Time, s")
        a.set_xlim(0, 120)
        a.grid(True, which="both", lw=0.3, alpha=0.5)
    nlos = sum(int((~np.asarray(r["los_log"], bool)).sum()) for d in (gs, st, on) for r in d.values())
    fig.text(0.70, 0.005, f"(b), (c): ▼ = run end (rendezvous stop or 120 s). Steps without line of sight "
             f"between the UAVs in all runs: {nlos}.", fontsize=7, ha="center")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig8_mc.{ext}", dpi=200)

    md = ["# Fig. 11 data (fig8_mc.py; ANC 5 dB, 10 seeds × 120 s)\n",
          f"GS tracker, 111 dB, after {WARMUP_S:.0f} s, all runs pooled: median {med:.0f} m, p90 {p90:.0f} m.\n"]
    for name, rows in (("130 dB, rotors stopped", r_st), ("130 dB, rotors on (ANC 5 dB)", r_on)):
        md += [f"\n## Onboard EKF, {name}\n", "| Seed | EKF steps | err median m | std median m | distance median m |",
               "|---|---|---|---|---|"]
        for s, n, e, sd, d in rows:
            md.append(f"| {s} | {n} | " + " | ".join("—" if not np.isfinite(x) else f"{x:.0f}" for x in (e, sd, d)) + " |")
    (out / "fig8.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
