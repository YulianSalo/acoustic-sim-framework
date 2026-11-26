"""Onboard bearing in the scenario runs: usable share, steering error and elevation sign.

Per seed (L_W --lw, default 111 dB; 120 s): steps, end reason, onboard-usable share (per-line gate
10·lg(N·Σ s_n) ≥ 12 dB, or the broadband gate snr_log ≥ −5 dB for --gate broadband; both with the
level ≥ follow threshold), median 3-D steering-direction error and the share of usable steps with
the correct elevation sign (doa_el_log vs truth), GS snapshot-fix median.

Requires the SRTM tile terrain_data/N50E019.hgt. Run time ≈ 2 min:
  python paper/onboard_gate_check.py [--gate line|broadband] [--lw 111] [--anc 5] [--seeds 1-10]
Output: table on stdout (reference copy: results/onboard_gate_check.out, --lw 130 --anc 5).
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
    seed, gate, lw, anc = args
    from acoustic_tracking.environment.terrain import load_terrain
    from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature
    from terrain_uav_poc.simulation import SimConfig, run_scenario, scenario_half_size, setup_scenario
    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=120.0,
                    engine_signature=PistonEngineSignature(source_lw_db=lw),
                    **({} if anc is None else {"noise_cancellation_db": anc}))
    with contextlib.redirect_stdout(io.StringIO()):
        terrain = load_terrain(common.terrain_tile(), half_size_m=scenario_half_size(cfg))
        r = run_scenario(terrain, cfg, setup_scenario(terrain, cfg, rng_seed=seed))
    n = len(r.doa_el_log)
    level = 10 * np.log10(np.maximum(np.asarray(r.int_log), 1e-30) / 1e-12)[:n]
    ok = (np.asarray(r.snr_line_log)[:n] >= 12.0) if gate == "line" else (np.asarray(r.snr_log)[:n] >= -5.0)
    use = ok & (level >= cfg.follow_db_threshold)
    d = np.asarray(r.src_log)[:n] - np.asarray(r.uav_log)[:n]
    el_true = np.arctan2(d[:, 2], np.linalg.norm(d[:, :2], axis=1))
    el_meas = np.asarray(r.doa_el_log)
    err = np.degrees(np.asarray(r.doa_error_log))
    gs = np.asarray(r.gs_triang_error_log)[::5]
    gs = gs[np.isfinite(gs)]
    return dict(seed=seed, steps=len(r.times), end=r.end_reason or "-", use=float(use.mean()),
                err=float(np.median(err[use])) if use.any() else float("nan"),
                sign=float(np.mean(np.sign(el_meas[use]) == np.sign(el_true[use]))) if use.any() else float("nan"),
                gs=float(np.median(gs)) if gs.size else float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", choices=("line", "broadband"), default="line")
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--lw", type=float, default=111.0)
    ap.add_argument("--anc", type=float, default=None,
                    help="noise_cancellation_db override (dB); default = SimConfig (15)")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run_seed, [(s, a.gate, a.lw, a.anc) for s in seeds]))
    print(f"gate={a.gate} L_W={a.lw:.0f} dB ANC={'default' if a.anc is None else f'{a.anc:g} dB'}")
    print(f"{'seed':>4} {'steps':>5} {'end':>13} {'usable %':>8} {'err deg':>7} {'el sign %':>9} {'GS fix m':>8}")
    for r in res:
        print(f"{r['seed']:4d} {r['steps']:5d} {r['end']:>13} {100 * r['use']:8.1f} {r['err']:7.1f} "
              f"{100 * r['sign']:9.0f} {r['gs']:8.1f}")


if __name__ == "__main__":
    main()
