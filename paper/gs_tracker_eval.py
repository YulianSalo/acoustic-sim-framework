"""Ground-station tracker vs snapshot triangulation: Monte Carlo evaluation.

Runs ``run_scenario`` for several seeds and compares, against ground truth:
  - snapshot fix: ``triangulate_from_stations`` every GS cycle (1 s), no memory;
  - tracker: ``fusion/gs_tracking.GroundStationTracker`` (2-D CV EKF over all bearings, retarded-time
    measurement model), predicted to each step.
Also reports the tracker's 2-D NEES (consistency: chi-square, 2 dof, mean 2). Statistics after a
10 s warm-up; per-seed median / p90, and the median over seeds.

Analysis-only overrides (no package change; set in the worker processes):
  --floor      GS bearing floor (deg): wraps ``simulated_sensor.doa_sigma_crb`` with sigma_min_deg
  --gs-height  GS array height AGL (m): sets ``terrain_uav_poc.simulation.GS_HEIGHT_AGL``
  --spacing    GS corner-centre distance (m): SimConfig(gs_spacing=...)
  --src-speed  source airspeed V ± 1.5 m/s (SimConfig source_speed_min/max; default 39–42 m/s)
  --rpm-map    'code' = PistonEngineSignature default (5000–6500 rpm over 35–42 m/s, clipped);
               'alt' = 5500 rpm at 38.9 m/s to 7500 rpm (rated power) at 50 m/s, clipped
The airborne ANC is not set (SimConfig default 15 dB); at 111 dB the ground-station results are
identical per seed to the ANC 5 dB runs of sensitivity_runs.py (case base_111).

Paper: Table gs_tt row 3 (main result), Table gs_sens (main case, bearing floor 1° and 5°, station
spacing, mast height, target speed), Fig. 12 (spacing sweep). Commands: see paper/Makefile.
Requires the SRTM tile terrain_data/N50E019.hgt. Run time ≈ 2 min for 10 seeds × 120 s:
  python paper/gs_tracker_eval.py [--seeds 1-10] [--time 120] [--lw 111] [--spacing 2000] [--floor 0.5]
      [--gs-height 5] [--src-speed 50 --rpm-map code|alt] [--json NAME.json]
Output: markdown table on stdout; --json writes the per-seed results (a bare file name goes to
paper/results/).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (repository root on sys.path)

CHI2_2_95 = (0.0506, 7.378)          # two-sided 95 % band of chi-square(2)
WARMUP_S = 10.0
_ORIG: dict = {}                     # originals, kept across reused worker processes


def engine(lw: float, rpm_map: str):
    from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature
    if rpm_map == "code":
        return PistonEngineSignature(source_lw_db=lw)
    # firing frequency f0 = N_cyl · n / 60 = n / 15 for the 4-cylinder engine
    return PistonEngineSignature(source_lw_db=lw, v_min=38.9, v_max=50.0,
                                 f0_min=5500.0 / 15.0, f0_max=7500.0 / 15.0)


def run_seed(args: tuple) -> dict:
    seed, max_time, lw, spacing, floor, gs_height, src_speed, rpm_map = args
    import functools
    import acoustic_tracking.sensing.simulated_sensor as ss
    import terrain_uav_poc.simulation as sim
    # analysis-only overrides (no package change): GS bearing floor, GS array height AGL
    _ORIG.setdefault("crb", ss.doa_sigma_crb)
    _ORIG.setdefault("h", sim.GS_HEIGHT_AGL)
    ss.doa_sigma_crb = (_ORIG["crb"] if floor == 0.5
                        else functools.partial(_ORIG["crb"], sigma_min_deg=floor))
    sim.GS_HEIGHT_AGL = gs_height
    from acoustic_tracking.environment.terrain import load_terrain
    from terrain_uav_poc.simulation import SimConfig, run_scenario, scenario_half_size, setup_scenario
    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=max_time,
                    engine_signature=engine(lw, rpm_map), gs_spacing=spacing,
                    **({} if src_speed is None else
                       {"source_speed_min": src_speed - 1.5, "source_speed_max": src_speed + 1.5}))
    with contextlib.redirect_stdout(io.StringIO()):
        terrain = load_terrain(common.terrain_tile(), half_size_m=scenario_half_size(cfg))
        sc = setup_scenario(terrain, cfg, rng_seed=seed)
        r = run_scenario(terrain, cfg, sc)
    t = np.asarray(r.times)
    late = t >= WARMUP_S
    snap = np.asarray(r.gs_triang_error_log)[::5]          # one value per GS cycle
    snap = snap[np.isfinite(snap)]
    trk = np.asarray(r.gs_track_err_log)
    nees = np.asarray(r.gs_track_nees_log)
    ok = late & np.isfinite(trk)
    n_ok = nees[ok & np.isfinite(nees)]
    return dict(
        seed=seed, steps=int(len(t)), src_agl=float(sc["source_agl"]),
        snap_med=float(np.median(snap)) if snap.size else float("nan"),
        snap_p90=float(np.percentile(snap, 90)) if snap.size else float("nan"),
        trk_cover=float(np.isfinite(trk).mean()),
        trk_med=float(np.median(trk[ok])) if ok.any() else float("nan"),
        trk_p90=float(np.percentile(trk[ok], 90)) if ok.any() else float("nan"),
        nees_mean=float(np.mean(n_ok)) if n_ok.size else float("nan"),
        nees_in95=float(np.mean((n_ok >= CHI2_2_95[0]) & (n_ok <= CHI2_2_95[1]))) if n_ok.size else float("nan"),
    )


def parse_seeds(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--time", type=float, default=120.0)
    ap.add_argument("--lw", type=float, default=111.0)
    ap.add_argument("--spacing", type=float, default=2000.0, help="GS corner-centre distance (m)")
    ap.add_argument("--floor", type=float, default=0.5, help="GS bearing floor (deg)")
    ap.add_argument("--gs-height", type=float, default=5.0, help="GS array height AGL (m)")
    ap.add_argument("--src-speed", type=float, default=None, help="source airspeed centre (m/s), ±1.5")
    ap.add_argument("--rpm-map", choices=("code", "alt"), default="code")
    ap.add_argument("--json", default=None, help="write per-seed results to this file")
    a = ap.parse_args()
    seeds = parse_seeds(a.seeds)
    with ProcessPoolExecutor(min(len(seeds), os.cpu_count() or 4)) as ex:
        rows = list(ex.map(run_seed, [(s, a.time, a.lw, a.spacing, a.floor, a.gs_height, a.src_speed, a.rpm_map) for s in seeds]))
    print(f"L_W = {a.lw} dB, GS spacing {a.spacing:.0f} m, floor {a.floor}°, GS height {a.gs_height:.0f} m, source speed {'39-42 (code)' if a.src_speed is None else f'{a.src_speed:g} ± 1.5'} m/s, rpm map {a.rpm_map}, {a.time:.0f} s per seed, tracker stats after {WARMUP_S:.0f} s\n")
    print("| Seed | Source AGL (m) | Snapshot fix err med / p90 (m) | Tracker err med / p90 (m) | "
          "Track coverage | NEES mean | NEES in 95 % band |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['seed']} | {r['src_agl']:.0f} | {r['snap_med']:.0f} / {r['snap_p90']:.0f} | "
              f"{r['trk_med']:.0f} / {r['trk_p90']:.0f} | {100 * r['trk_cover']:.0f} % | "
              f"{r['nees_mean']:.1f} | {100 * r['nees_in95']:.0f} % |")
    med = lambda k: float(np.nanmedian([r[k] for r in rows]))  # noqa: E731
    print(f"| **median** | | {med('snap_med'):.0f} / {med('snap_p90'):.0f} | "
          f"{med('trk_med'):.0f} / {med('trk_p90'):.0f} | {100 * med('trk_cover'):.0f} % | "
          f"{med('nees_mean'):.1f} | {100 * med('nees_in95'):.0f} % |")
    if a.json:
        common.results_path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
