"""Ground-station tracker error at higher target speed: where the error comes from (paper Sec. 8.5).

Per step after the 10 s warm-up (all seeds pooled): tracker error, 2-D NEES, distance of the true
source from the station centroid, inside / outside the station convex hull, lateral acceleration of
the true path, and the error split into along-track (on the true velocity; < 0 = estimate behind the
source = lag) and cross-track parts. Tables: error by distance bin, by hull flag, by manoeuvre
(paper: turning share 44 % at 39–42 m/s, 67 % at 50 m/s), and the time share per bin.
Optional analysis-only override of the GS tracker sigma_accel (``GroundStationTracker`` default,
10 m/s²), set on the class in the worker processes (no package change).

Requires the SRTM tile terrain_data/N50E019.hgt. Run time ≈ 2 min per call:
  python paper/gs_speed_diag.py [--src-speed 50] [--gs-sigma-a 10]
Output: tables on stdout (reference copies: results/gs_speed_diag_40.out (default speed),
results/gs_speed_diag_50.out (--src-speed 50)).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (repository root on sys.path)

WARMUP_S = 10.0
D_BINS = (0, 500, 1000, 1500, 2000, 3000, 1e9)
TURN_A = 1.0          # m/s^2, |lateral accel| above this = turning


def hull_inside(pts: np.ndarray, hull: np.ndarray) -> np.ndarray:
    """Points (N, 2) inside the convex polygon hull (M, 2, counter-clockwise)."""
    inside = np.ones(len(pts), bool)
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        cross = (b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])
        inside &= cross >= 0
    return inside


def convex_hull(p: np.ndarray) -> np.ndarray:
    """Monotone chain, counter-clockwise."""
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and np.cross(h[-1] - h[-2], q - h[-2]) <= 0:
                h.pop()
            h.append(q)
        return h
    lo, up = half(p), half(p[::-1])
    return np.array(lo[:-1] + up[:-1])


def run_seed(args) -> dict:
    seed, src_speed, sigma_a = args
    import acoustic_tracking.fusion.gs_tracking as gt
    gt.GroundStationTracker.__init__.__kwdefaults__["sigma_accel"] = sigma_a   # analysis-only
    from acoustic_tracking.environment.terrain import load_terrain
    from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature
    from terrain_uav_poc.simulation import SimConfig, run_scenario, scenario_half_size, setup_scenario
    over = {} if src_speed is None else {"source_speed_min": src_speed - 1.5,
                                         "source_speed_max": src_speed + 1.5}
    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=120.0,
                    engine_signature=PistonEngineSignature(source_lw_db=111.0), **over)
    with contextlib.redirect_stdout(io.StringIO()):
        terrain = load_terrain(common.terrain_tile(), half_size_m=scenario_half_size(cfg))
        sc = setup_scenario(terrain, cfg, rng_seed=seed)
        r = run_scenario(terrain, cfg, sc)
    t = np.asarray(r.times, float)
    src = np.asarray(r.src_log, float)[:, :2]
    est = np.asarray(r.gs_track_pos_log, float)
    err = np.asarray(r.gs_track_err_log, float)
    nees = np.asarray(r.gs_track_nees_log, float)
    vel = np.gradient(src, t, axis=0)
    acc = np.gradient(vel, t, axis=0)
    spd = np.linalg.norm(vel, axis=1)
    u = vel / np.maximum(spd, 1e-6)[:, None]
    a_lat = np.abs(u[:, 0] * acc[:, 1] - u[:, 1] * acc[:, 0])
    e = est - src
    along = np.sum(e * u, axis=1)
    cross = u[:, 0] * e[:, 1] - u[:, 1] * e[:, 0]
    st = np.asarray(sc["ground_stations"], float)[:, :2]
    d_c = np.linalg.norm(src - st.mean(axis=0), axis=1)
    inside = hull_inside(src, convex_hull(st))
    ok = (t >= WARMUP_S) & np.isfinite(err)
    return dict(seed=seed, err=err[ok], nees=nees[ok], d=d_c[ok], inside=inside[ok],
                turn=(a_lat[ok] > TURN_A), along=along[ok], cross=cross[ok], spd=spd[ok],
                path_km=float(np.sum(np.linalg.norm(np.diff(src, axis=0), axis=1)) / 1e3))


def row(name, m, pool, n_all):
    if m.sum() == 0:
        return f"| {name} | 0 % | — | — | — | — |"
    e, nz, al = pool["err"][m], pool["nees"][m], pool["along"][m]
    return (f"| {name} | {100 * m.sum() / n_all:.0f} % | {np.median(e):.0f} / {np.percentile(e, 90):.0f} | "
            f"{np.nanmean(nz):.1f} | {np.median(al):+.0f} | {np.median(np.abs(pool['cross'][m])):.0f} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--src-speed", type=float, default=None)
    ap.add_argument("--gs-sigma-a", type=float, default=10.0)
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(run_seed, [(s, a.src_speed, a.gs_sigma_a) for s in seeds]))
    pool = {k: np.concatenate([r[k] for r in rows]) for k in
            ("err", "nees", "d", "inside", "turn", "along", "cross", "spd")}
    n = len(pool["err"])
    sp = "39-42 (code)" if a.src_speed is None else f"{a.src_speed:g} ± 1.5"
    print(f"Source {sp} m/s, GS sigma_a {a.gs_sigma_a:g} m/s², 111 dB, 120 s, steps after {WARMUP_S:.0f} s "
          f"pooled over {len(rows)} seeds (N = {n}); mean speed {pool['spd'].mean():.1f} m/s; "
          f"path {np.mean([r['path_km'] for r in rows]):.1f} km per seed\n")
    hdr = ("| {} | time share | err med / p90 (m) | NEES mean | along-track med (m, < 0 = lag) | "
           "|cross| med (m) |\n|---|---|---|---|---|---|")
    print(hdr.format("All"))
    print(row("all", np.ones(n, bool), pool, n))
    print("\n" + hdr.format("Distance from station centroid"))
    for d0, d1 in zip(D_BINS[:-1], D_BINS[1:]):
        lab = f"{d0 / 1e3:g}–{d1 / 1e3:g} km" if d1 < 1e8 else f"> {d0 / 1e3:g} km"
        print(row(lab, (pool["d"] >= d0) & (pool["d"] < d1), pool, n))
    print("\n" + hdr.format("Station hull"))
    print(row("inside", pool["inside"], pool, n))
    print(row("outside", ~pool["inside"], pool, n))
    print("\n" + hdr.format(f"Manoeuvre (|a_lat| > {TURN_A:g} m/s²)"))
    print(row("straight", ~pool["turn"], pool, n))
    print(row("turning", pool["turn"], pool, n))
    print("\n| Seed | err med (m) | NEES mean | outside hull | turning | along med (m) | path km |\n|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['seed']} | {np.median(r['err']):.0f} | {np.nanmean(r['nees']):.1f} | "
              f"{100 * np.mean(~r['inside']):.0f} % | {100 * np.mean(r['turn']):.0f} % | "
              f"{np.median(r['along']):+.0f} | {r['path_km']:.1f} |")


if __name__ == "__main__":
    main()
