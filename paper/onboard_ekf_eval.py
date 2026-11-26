"""Onboard bearing-only EKF in the scenario runs (paper Sec. 8.4: EKF runs, errors, zenith share).

Per seed (120 s, L_W --lw, ANC --anc): number of steps with the EKF initialised, EKF 3-D error
median / last (m, ``ekf_err_log``), share of tracked steps with |true el| > 75 deg (near the zenith
of the array), onboard usable share (per-line gate 12 dB and level ≥ follow threshold), steering
error median (deg). The EKF runs only while the onboard bearing is used.

Requires the SRTM tile terrain_data/N50E019.hgt. Run time ≈ 2 min:
  python paper/onboard_ekf_eval.py [--lw 130] [--anc 5] [--seeds 1-10]
Output: table on stdout (reference copy: results/onboard_ekf_eval.out, --lw 130 --anc 5).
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


def run_seed(args):
    seed, lw, anc = args
    from acoustic_tracking.environment.terrain import load_terrain
    from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature
    from terrain_uav_poc.simulation import SimConfig, run_scenario, scenario_half_size, setup_scenario
    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=120.0,
                    engine_signature=PistonEngineSignature(source_lw_db=lw),
                    **({} if anc is None else {"noise_cancellation_db": anc}))
    with contextlib.redirect_stdout(io.StringIO()):
        terrain = load_terrain(common.terrain_tile(), half_size_m=scenario_half_size(cfg))
        r = run_scenario(terrain, cfg, setup_scenario(terrain, cfg, rng_seed=seed))
    e = np.asarray(r.ekf_err_log, float)
    trk = np.isfinite(e) & (e > 0)
    n = len(r.doa_el_log)
    d = np.asarray(r.src_log)[:n] - np.asarray(r.uav_log)[:n]
    el = np.degrees(np.arctan2(d[:, 2], np.linalg.norm(d[:, :2], axis=1)))
    tr = trk[:n]
    snr = np.asarray(r.snr_line_log)[:n]
    lvl = 10 * np.log10(np.maximum(np.asarray(r.int_log)[:n], 1e-30) / 1e-12)
    use = (snr >= 12.0) & (lvl >= cfg.follow_db_threshold) & (np.asarray(r.times)[:n] > 0)
    err = np.degrees(np.asarray(r.doa_error_log))[:n]
    return dict(seed=seed, steps=len(r.times), end=r.end_reason or "-", n_trk=int(trk.sum()),
                ekf_med=float(np.median(e[trk])) if trk.any() else float("nan"),
                ekf_last=float(e[trk][-1]) if trk.any() else float("nan"),
                zen=float(np.mean(np.abs(el[tr]) > 75.0)) if tr.any() else float("nan"),
                use=float(use.mean()), steer=float(np.median(err[use])) if use.any() else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lw", type=float, default=130.0)
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--anc", type=float, default=None,
                    help="noise_cancellation_db override (dB); default = SimConfig (15)")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run_seed, [(s, a.lw, a.anc) for s in range(int(lo), int(hi or lo) + 1)]))
    print(f"L_W={a.lw:.0f} dB ANC={'default' if a.anc is None else f'{a.anc:g} dB'}")
    print("seed steps          end  EKF steps  EKF err med / last (m)  |el|>75 share  usable %  steer err deg")
    for r in res:
        print(f"{r['seed']:4d} {r['steps']:5d} {r['end']:>12} {r['n_trk']:9d}   {r['ekf_med']:9.0f} / {r['ekf_last']:7.0f}"
              f"       {100 * r['zen']:6.1f} %    {100 * r['use']:6.1f}   {r['steer']:8.1f}")


if __name__ == "__main__":
    main()
