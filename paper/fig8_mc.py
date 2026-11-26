"""Paper Fig. 11: tracking errors over time from Monte Carlo scenario runs.

Simulation step (--run): run_scenario for each case × seed (10 seeds × 120 s, ANC 5 dB = main
value), save the time series to results/fig8/<case>_s<seed>.npz. Plot step (default): plot from
the saved files (fig8_plot.py).

Cases (same configuration as sensitivity_runs.py, ANC 5 dB):
  gs_111       L_W 111 dB                 → ground-station tracker error and 1σ vs time (panel a)
  air_130_stop L_W 130 dB, rotors stopped → onboard EKF error and std vs time (panel b)
  air_130_on   L_W 130 dB, rotors on      → onboard EKF (panel c; few seeds run the EKF)

Truth is used only for the error metrics (gs_track_err_log, ekf_err_log), as in the code.

Inputs (plot step): results/fig8/*.npz (shipped; 30 files).
Outputs: figures/fig8_mc.{png,pdf}, figures/fig8.md (per-seed summary).
Requires the SRTM tile terrain_data/N50E019.hgt for --run.
  python paper/fig8_mc.py --run    (simulation, ≈ 5–10 min; overwrites results/fig8/)
  python paper/fig8_mc.py          (plot only, ≈ 5 s)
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

DATA = common.RESULTS / "fig8"
OUT = common.FIGURES
ANC = 5.0
CASES = {
    "gs_111": (111.0, {}),
    "air_130_stop": (130.0, {"lift_rotors_stopped": True}),
    "air_130_on": (130.0, {}),
}
KEYS = ("times", "dist_log", "los_log", "gs_triang_error_log", "gs_track_err_log", "gs_track_cov_log", "gs_track_nees_log",
        "ekf_err_log", "ekf_std_log", "snr_line_log", "doa_el_log", "int_log")


def run_seed(args):
    case, seed, max_time = args
    lw, over = CASES[case]
    from acoustic_tracking.environment.terrain import load_terrain
    from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature
    from terrain_uav_poc.simulation import SimConfig, run_scenario, scenario_half_size, setup_scenario
    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=max_time, noise_cancellation_db=ANC,
                    engine_signature=PistonEngineSignature(source_lw_db=lw), **over)
    with contextlib.redirect_stdout(io.StringIO()):
        terrain = load_terrain(common.terrain_tile(), half_size_m=scenario_half_size(cfg))
        r = run_scenario(terrain, cfg, setup_scenario(terrain, cfg, rng_seed=seed))
    arrs = {k: np.asarray(getattr(r, k)) for k in KEYS}
    arrs["n_snap"] = np.array(max(1, int(round(cfg.doa_tau_int * cfg.doa_bin_hz))))
    arrs["follow_db"] = np.array(cfg.follow_db_threshold)
    np.savez_compressed(DATA / f"{case}_s{seed}.npz", **arrs)
    return case, seed, {k: v.shape for k, v in arrs.items()}


def run(seeds, max_time, cases):
    DATA.mkdir(parents=True, exist_ok=True)
    jobs = [(c, s, max_time) for c in cases for s in seeds]
    with ProcessPoolExecutor() as ex:
        for case, seed, shapes in ex.map(run_seed, jobs):
            print(case, seed, shapes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--time", type=float, default=120.0)
    ap.add_argument("--cases", default=",".join(CASES))
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    if a.run:
        run(seeds, a.time, a.cases.split(","))
    else:
        from fig8_plot import plot   # noqa: PLC0415 (plot step kept separate)
        OUT.mkdir(parents=True, exist_ok=True)
        plot(DATA, OUT, seeds)


if __name__ == "__main__":
    main()
