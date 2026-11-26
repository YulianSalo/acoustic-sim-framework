"""Paper Fig. 1 (scenario area with one illustrative run) and Fig. 5 (microphone arrays).

Fig. 1: scenario area (SRTM N50E019, centre 50.5° N 19.5° E, ±gs_spacing/√2 + 1 km), the five
ground stations, the target path and the tracking-UAV path of one run (seed --seed, L_W 111 dB,
ANC 5 dB, 120 s), the target waypoints of that run (large) and of the Monte Carlo seeds 1–10 (small;
without the shown seed if it is among them).
  Seed 41: the run with the largest reachable start distance among seeds 1–50 (start positions by
  seed choice, no hand placement). The tracking-UAV start is drawn sep_min–sep_max from the target
  start (sep_max 6000 m, sep_min from --sep-min, lowered in 100 m steps until setup_scenario finds
  a start; 3800 m requested gives a start 3.7 km away). This changes the random draws before the
  station placement, so this run differs from the default-configuration runs of fig8_mc.py.
  Both paths are drawn up to the first logged time with true horizontal distance < --stop-m (150 m,
  of the order of the ground-station tracker p90); the run itself is not changed. If the UAVs never
  get that close, the full paths are drawn.
  GS spacing: --spacing (default 2000 m = SimConfig default, paper main case). The area follows
  from it (scenario_half_size: spacing/√2 + 1000 m). Other spacings write fig2_scenario_<s>km.*.
Fig. 5: microphone positions of the airborne pyramid (``array_offsets(MIC_ARM, mic_centre_height)``)
and the ground-station triangle (``GS_MIC_OFFSETS``), plan and side view, with pair spacings.

Requires the SRTM tile terrain_data/N50E019.hgt (Fig. 1 only).
Outputs: figures/fig2_scenario.{png,pdf} (paper Fig. 1), figures/fig3_arrays.{png,pdf} (paper Fig. 5)
Run time ≈ 1–2 min (one 120 s scenario run):
  python paper/fig_scenario.py [--only 2|3|23] [--spacing 2000] [--stop-m 150] [--seed 41] [--sep-min 3800]
  (--only 2 = scenario figure, 3 = array figure)
"""
from __future__ import annotations

import contextlib
import io
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (repository root on sys.path)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from acoustic_tracking.environment.terrain import CENTER_LAT, CENTER_LON, load_terrain  # noqa: E402
from acoustic_tracking.sensing.mic_array import GS_MIC_OFFSETS, MIC_ARM, array_offsets  # noqa: E402
from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature  # noqa: E402
from terrain_uav_poc.simulation import SimConfig, run_scenario, scenario_half_size, setup_scenario  # noqa: E402

OUT = common.FIGURES
GS_SPACING_M = 2000.0     # default corner-centre distance of the X layout (= code default; --spacing)
STOP_DIST_M = 150.0       # paths drawn up to the first time the true horizontal distance is below this
                          # (--stop-m; 150 m ≈ GS tracker p90 at 2 km spacing)
WP_COLOR = "#ff00ff"      # magenta: not in the "terrain" colormap
SEED = 41                 # shown run (--seed)
SEP_MIN_M, SEP_MAX_M = 3800.0, 6000.0   # follower start distance from the source start (SimConfig 1000 / 3000 m);
SEP_STEP_M = 100.0                      # sep_min is lowered in these steps if setup_scenario finds no start
WARMUP_S = 10.0           # GS tracker statistics after this time (as gs_tracker_eval.py)


def fig2(spacing: float = GS_SPACING_M, stop_m: float = STOP_DIST_M, seed: int = SEED,
         sep_min0: float = SEP_MIN_M):
    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=120.0, noise_cancellation_db=5.0,
                    engine_signature=PistonEngineSignature(source_lw_db=111.0), gs_spacing=spacing)
    with contextlib.redirect_stdout(io.StringIO()):
        ter = load_terrain(common.terrain_tile(), half_size_m=scenario_half_size(cfg))
        # small seeds give waypoints only; they are drawn before the follower start, so they do not
        # depend on sep (code-default sep here; some seeds have no start at a large sep_min)
        small = [s for s in range(1, 11) if s != seed]  # Monte Carlo seeds 1–10 without the shown one
        other = [setup_scenario(ter, cfg, rng_seed=s)["waypoints"] for s in small]
        cfg.sep_max = SEP_MAX_M
        for sep_min in np.arange(sep_min0, 999.0, -SEP_STEP_M):   # the shown run
            cfg.sep_min = float(sep_min)
            try:
                sc = setup_scenario(ter, cfg, rng_seed=seed)
                break
            except ValueError:
                continue
        else:
            raise ValueError("no follower start for any sep_min >= 1000 m")
        r = run_scenario(ter, cfg, sc)
    t, src, uav = np.asarray(r.times), np.asarray(r.src_log), np.asarray(r.uav_log)
    gs = sc["ground_stations"]
    d3 = np.linalg.norm(src - uav, axis=1)          # true 3-D distance at the logged times
    d2 = np.linalg.norm(src[:, :2] - uav[:, :2], axis=1)   # true horizontal distance (stop rule)
    close = np.flatnonzero(d2 < stop_m)
    stop = int(close[0]) if len(close) else None
    n = len(t) if stop is None else stop + 1
    src_p, uav_p = src[:n], uav[:n]                 # same interval for both paths
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    xs = np.linspace(ter.x_min, ter.x_max, 200)
    ys = np.linspace(ter.y_min, ter.y_max, 200)
    zz = np.array([[ter.terrain_z(x, y) for x in xs] for y in ys])
    lv0, lv1 = 20 * np.floor(zz.min() / 20), 20 * np.ceil(zz.max() / 20)
    im = ax.pcolormesh(xs / 1000, ys / 1000, zz, cmap="terrain", shading="auto", vmin=zz.min() - 40)
    cs = ax.contour(xs / 1000, ys / 1000, zz, levels=np.arange(lv0, lv1 + 1, 20), colors="k", linewidths=0.3)
    ax.clabel(cs, fontsize=5, fmt="%d")
    plt.colorbar(im, ax=ax, label="Ground elevation, m ASL", shrink=0.8)
    for wp in other:
        ax.plot(wp[:, 0] / 1000, wp[:, 1] / 1000, color=WP_COLOR, lw=0.4, alpha=0.45, zorder=3)
        ax.plot(wp[:, 0] / 1000, wp[:, 1] / 1000, "D", ls="none", ms=3.2, mfc=WP_COLOR, mec="w",
                mew=0.5, zorder=4)
    ax.plot([], [], "D-", color=WP_COLOR, lw=0.4, ms=3.2, mfc=WP_COLOR, mec="w", mew=0.5,
            label="target waypoints, Monte Carlo runs")
    wp1 = sc["waypoints"]
    ax.plot(src_p[:, 0] / 1000, src_p[:, 1] / 1000, color="C3", lw=1.6, zorder=5, label="target path, illustrative run")
    ax.plot(wp1[:, 0] / 1000, wp1[:, 1] / 1000, "D", ls="none", ms=6, mfc=WP_COLOR, mec="k", mew=0.9,
            zorder=7, label="target waypoints, illustrative run")
    uav_lab = ("tracking UAV, illustrative run" if stop is not None
               else f"tracking UAV, illustrative run (horizontal dist ≥ {d2.min():.0f} m)")
    ax.plot(uav_p[:, 0] / 1000, uav_p[:, 1] / 1000, color="C0", lw=1.2, ls="--", zorder=5, label=uav_lab)
    ax.plot(src[0, 0] / 1000, src[0, 1] / 1000, "o", color="C3", ms=4, mec="k", mew=0.5, zorder=8)
    ax.plot(uav[0, 0] / 1000, uav[0, 1] / 1000, "o", color="C0", ms=5, zorder=8)
    if stop is not None:
        for p, c in ((src_p[-1], "C3"), (uav_p[-1], "C0")):
            ax.plot(p[0] / 1000, p[1] / 1000, "X", color=c, ms=9, mec="k", mew=0.8, zorder=8)
        ax.plot([], [], "X", color="0.6", ms=8, mec="k", mew=0.8, ls="none",
                label=f"stop: horizontal distance < {stop_m:.0f} m at t = {t[stop]:.1f} s")
    ax.plot(gs[:, 0] / 1000, gs[:, 1] / 1000, "^", color="k", ms=8, mfc="w", mew=1.5, label="ground stations")
    wx, wy = ter.x_min / 1000 + 0.5, ter.y_max / 1000 - 0.45
    ax.annotate("", (wx + 0.55, wy), (wx, wy), arrowprops=dict(arrowstyle="->", lw=1.2))   # blows toward east
    ax.text(wx - 0.05, wy + 0.1, "wind 5 m s⁻¹ (from W)", fontsize=7, zorder=9,
            bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="none", alpha=0.8))
    ax.set_xlabel("East, km")
    ax.set_ylabel("North, km")
    ax.set_aspect("equal")
    ax.set_title(f"Scenario area (SRTM N50E019, centre {CENTER_LAT:.1f}° N {CENTER_LON:.1f}° E)", fontsize=9)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        tag = "" if spacing == 2000.0 else f"_{spacing / 1000:g}km"
        fig.savefig(OUT / f"fig2_scenario{tag}.{ext}", dpi=200)
    print(f"area ±{scenario_half_size(cfg):.0f} m; terrain {zz.min():.0f}–{zz.max():.0f} m; "
          f"seed {seed}: run {r.times[-1]:.1f} s, target AGL {sc['source_agl']:.0f} m, "
          f"follower {sc['uav_speed']:.0f} m/s, start sep {sc['initial_sep']:.0f} m")
    print(f"sep_min / sep_max used: {cfg.sep_min:.0f} / {cfg.sep_max:.0f} m (requested {sep_min0:.0f} / {SEP_MAX_M:.0f})")
    print(f"start: target ({src[0, 0]:.0f}, {src[0, 1]:.0f}, {src[0, 2]:.0f}) m, tracking UAV ({uav[0, 0]:.0f}, "
          f"{uav[0, 1]:.0f}, {uav[0, 2]:.0f}) m; horizontal sep {np.linalg.norm(src[0, :2] - uav[0, :2]):.0f} m")
    print(f"GS spacing {cfg.gs_spacing:.0f} m; stations (x, y, z) m:")
    for k, g in enumerate(gs):
        print(f"  GS{k}: {g[0]:8.0f} {g[1]:8.0f} {g[2]:6.0f}")
    seg = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())   # noqa: E731
    k0 = int(np.argmin(d3))
    print(f"3-D distance: min {d3[k0]:.0f} m at t {t[k0]:.1f} s (horizontal min "
          f"{np.linalg.norm(src[:, :2] - uav[:, :2], axis=1).min():.0f} m)")
    if stop is None:
        print(f"horizontal distance never < {stop_m:.0f} m: full paths drawn")
    else:
        print(f"stop: t {t[stop]:.1f} s, horizontal distance {d2[stop]:.1f} m, 3-D distance {d3[stop]:.1f} m "
              f"(step {stop}; previous step t {t[stop - 1]:.1f} s, horizontal {d2[stop - 1]:.1f} m)")
    print(f"path length drawn (3-D): target {seg(src_p):.0f} m, tracking UAV {seg(uav_p):.0f} m; "
          f"full run: target {seg(src):.0f} m, tracking UAV {seg(uav):.0f} m")
    trk = np.asarray(r.gs_track_err_log)
    ok = (t >= WARMUP_S) & np.isfinite(trk)
    print(f"GS tracker error (t >= {WARMUP_S:.0f} s, {ok.sum()} steps): median {np.median(trk[ok]):.0f} m, "
          f"p90 {np.percentile(trk[ok], 90):.0f} m")


def fig3():
    air = array_offsets(MIC_ARM, SimConfig().mic_centre_height)
    gsa = GS_MIC_OFFSETS
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, p, title, idx in ((axs[0], air, "Airborne pyramid: plan", (0, 1)),
                              (axs[1], air, "Airborne pyramid: side", (0, 2)),
                              (axs[2], gsa, "Ground station: plan", (0, 1))):
        for i, j in itertools.combinations(range(len(p)), 2):
            ax.plot(p[[i, j], idx[0]], p[[i, j], idx[1]], color="C7", lw=0.5)
        ax.plot(p[:, idx[0]], p[:, idx[1]], "o", color="C0", ms=8)
        labels = {}
        for k, q in enumerate(p):
            key = (round(float(q[idx[0]]), 4), round(float(q[idx[1]]), 4))
            labels.setdefault(key, []).append(f"m_{k}")
        for (x0, y0), names in labels.items():
            ax.text(x0 + 0.015, y0 + 0.015, "$" + ", ".join(names) + "$", fontsize=8)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x, m")
        ax.set_ylabel("y, m" if idx[1] == 1 else "z, m")
        ax.grid(True, lw=0.3, alpha=0.5)
        ax.set_xlim(-0.3, 0.3)
        ax.set_ylim(-0.3, 0.3)
    d = sorted({round(float(np.linalg.norm(air[i] - air[j])), 3) for i, j in itertools.combinations(range(5), 2)})
    dg = sorted({round(float(np.linalg.norm(gsa[i] - gsa[j])), 3) for i, j in itertools.combinations(range(3), 2)})
    axs[0].text(-0.29, -0.28, f"pair spacings {', '.join(f'{x:.2f}' for x in d)} m", fontsize=7)
    axs[2].text(-0.29, -0.28, f"arm {np.linalg.norm(gsa[0]):.2f} m, spacing {dg[0]:.2f} m", fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig3_arrays.{ext}", dpi=200)
    print("airborne pair spacings", d, "GS", dg)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else "23"
    if "3" in only:
        fig3()
    spacing = float(sys.argv[sys.argv.index("--spacing") + 1]) if "--spacing" in sys.argv else GS_SPACING_M
    stop_m = float(sys.argv[sys.argv.index("--stop-m") + 1]) if "--stop-m" in sys.argv else STOP_DIST_M
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else SEED
    if "2" in only:
        sep0 = float(sys.argv[sys.argv.index("--sep-min") + 1]) if "--sep-min" in sys.argv else SEP_MIN_M
        fig2(spacing, stop_m, seed, sep0)
