"""Scenario sensitivity runs: 10 seeds × 120 s per case, sensing metrics only.

Cases (SimConfig overrides; L_W via PistonEngineSignature.source_lw_db):
  L_W 111 / 120 / 130 dB (baseline config)
  at 130 dB (where the onboard bearing is used at all): tau_int 1 / 2 s; wing TE ±10 dB
    (wing_aero_ref_spl 52 / 72); flow ±10 dB (windscreen_reduction_db 16 / -4, i.e. flow level
    -10 / +10 dB against the 6 dB baseline); windscreen 12 dB; rotor residue ±10 dB
    (noise_cancellation_db 25 / 5); lift rotors stopped; ANC 0 / 15 dB (130_anc0 / 130_anc15)
  at 111 dB: GS bearing sigma floor 1 / 2 deg (doa_sigma_crb sigma_min_deg, default 0.5; set by
    wrapping simulated_sensor.doa_sigma_crb in the worker: GS only, no package change)
  acoustic turbulence Cn2 = 1e-7 (the SimConfig default 1e-14 is negligible: ≤ 0.004 dB) at
    111 dB, 130 dB and 130 dB with the rotors stopped
  --anc X: base noise_cancellation_db for every case that does not set it itself. The paper uses
    --anc 5 (main value); without it the SimConfig default (15 dB) applies.
Airspeed is NOT a case: setup_scenario draws the follower speed from 80–120 m/s (fixed in code;
changing it changes the closing geometry). Airspeed dependence: range_table.py, fig_range.py.

Metrics (sensing; guidance outcomes such as the end reason are listed but not evaluated):
  GS snapshot fix median / p90 (m), GS tracker median / p90 (m) and NEES mean (2-D)
  onboard usable share (per-line gate 10 lg(N sum s_n) >= 12 dB and level >= follow threshold),
    the largest true distance with a usable bearing, median steering error and elevation-sign
    share on usable steps
  effective per-line SNR 10 lg(N sum s_n) (dB) median per true-distance bin: geometry-binned, so
    it compares cases even where the flight paths differ

Paper: Table airborne; Table gs_sens rows source level 120 / 130 dB, bearing floor 2°, turbulence.
Requires the SRTM tile terrain_data/N50E019.hgt. Run time ≈ 2–3 min per case (15 default cases ≈ 40 min):
  python paper/sensitivity_runs.py --anc 5 --cases base_111,...,111_gsfloor2 --json sensitivity_runs.json
  python paper/sensitivity_runs.py --anc 5 --cases 111_cn2e-7,130_cn2e-7,130_stopped_cn2e-7 \
      --json sensitivity_runs_turbulence.json
Output: tables on stdout; JSON with args, per-seed rows and per-case summary in paper/results/.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import io
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (repository root on sys.path)

WARMUP_S = 10.0
GATE_DB = 12.0
DIST_BINS = (0, 200, 500, 1000, 2000, 10_000)

CASES = {
    "base_111": (111.0, {}, 0.5),
    "base_120": (120.0, {}, 0.5),
    "base_130": (130.0, {}, 0.5),
    "130_tau1": (130.0, {"doa_tau_int": 1.0}, 0.5),
    "130_tau2": (130.0, {"doa_tau_int": 2.0}, 0.5),
    "130_wing-10": (130.0, {"wing_aero_ref_spl": 52.0}, 0.5),
    "130_wing+10": (130.0, {"wing_aero_ref_spl": 72.0}, 0.5),
    "130_flow-10": (130.0, {"windscreen_reduction_db": 16.0}, 0.5),
    "130_flow+10": (130.0, {"windscreen_reduction_db": -4.0}, 0.5),
    "130_screen12": (130.0, {"windscreen_reduction_db": 12.0}, 0.5),
    "130_rotor-10": (130.0, {"noise_cancellation_db": 25.0}, 0.5),
    "130_rotor+10": (130.0, {"noise_cancellation_db": 5.0}, 0.5),
    "130_stopped": (130.0, {"lift_rotors_stopped": True}, 0.5),
    "130_anc0": (130.0, {"noise_cancellation_db": 0.0}, 0.5),
    "130_anc15": (130.0, {"noise_cancellation_db": 15.0}, 0.5),
    "111_gsfloor1": (111.0, {}, 1.0),
    "111_gsfloor2": (111.0, {}, 2.0),
    # acoustic turbulence (SimConfig default 1e-14 is an optical-scale value: ≤ 0.004 dB)
    "111_cn2e-7": (111.0, {"turbulence_Cn2": 1e-7}, 0.5),
    "130_cn2e-7": (130.0, {"turbulence_Cn2": 1e-7}, 0.5),
    "130_stopped_cn2e-7": (130.0, {"lift_rotors_stopped": True, "turbulence_Cn2": 1e-7}, 0.5),
}

_ORIG = {}


def run_seed(args):
    case, seed, max_time, anc = args
    lw, over, floor = CASES[case]
    if anc is not None:
        over = {"noise_cancellation_db": anc, **over}
    import acoustic_tracking.sensing.simulated_sensor as ss
    from acoustic_tracking.environment.terrain import load_terrain
    from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature
    from terrain_uav_poc.simulation import SimConfig, run_scenario, scenario_half_size, setup_scenario
    _ORIG.setdefault("crb", ss.doa_sigma_crb)                 # worker processes are reused
    ss.doa_sigma_crb = (_ORIG["crb"] if floor == 0.5
                        else functools.partial(_ORIG["crb"], sigma_min_deg=floor))
    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=max_time,
                    engine_signature=PistonEngineSignature(source_lw_db=lw), **over)
    with contextlib.redirect_stdout(io.StringIO()):
        terrain = load_terrain(common.terrain_tile(), half_size_m=scenario_half_size(cfg))
        sc = setup_scenario(terrain, cfg, rng_seed=seed)
        r = run_scenario(terrain, cfg, sc)
    ss.doa_sigma_crb = _ORIG["crb"]

    t = np.asarray(r.times)
    n = len(r.doa_el_log)
    n_snap = max(1, int(round(cfg.doa_tau_int * cfg.doa_bin_hz)))
    snr_eff = np.asarray(r.snr_line_log, float)[:n] + 10 * math.log10(n_snap)
    level = 10 * np.log10(np.maximum(np.asarray(r.int_log)[:n], 1e-30) / 1e-12)
    # step 0 excluded: the follower velocity is still 0 there (no wing/flow noise; artefact)
    moving = t[:n] > 0.0
    use = (snr_eff >= GATE_DB) & (level >= cfg.follow_db_threshold) & moving
    dist = np.asarray(r.dist_log, float)[:n]
    d = np.asarray(r.src_log)[:n] - np.asarray(r.uav_log)[:n]
    el_true = np.arctan2(d[:, 2], np.linalg.norm(d[:, :2], axis=1))
    el_meas = np.asarray(r.doa_el_log)
    err = np.degrees(np.asarray(r.doa_error_log))[:n]
    snap = np.asarray(r.gs_triang_error_log)[::5]
    snap = snap[np.isfinite(snap)]
    trk = np.asarray(r.gs_track_err_log)
    nees = np.asarray(r.gs_track_nees_log)
    ok = (t >= WARMUP_S) & np.isfinite(trk)
    bins = {}
    for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
        m = (dist >= lo) & (dist < hi) & np.isfinite(snr_eff) & moving
        bins[f"{lo}-{hi}"] = float(np.median(snr_eff[m])) if m.any() else float("nan")
    return dict(
        case=case, seed=seed, steps=int(len(t)), end=r.end_reason or "-",
        min_dist=float(np.nanmin(dist)) if n else float("nan"),
        snap_med=float(np.median(snap)) if snap.size else float("nan"),
        snap_p90=float(np.percentile(snap, 90)) if snap.size else float("nan"),
        trk_med=float(np.median(trk[ok])) if ok.any() else float("nan"),
        trk_p90=float(np.percentile(trk[ok], 90)) if ok.any() else float("nan"),
        nees=float(np.nanmean(nees[ok])) if ok.any() else float("nan"),
        use=float(use.mean()) if n else 0.0,
        use_maxdist=float(dist[use].max()) if use.any() else float("nan"),
        err=float(np.median(err[use])) if use.any() else float("nan"),
        sign=float(np.mean(np.sign(el_meas[use]) == np.sign(el_true[use]))) if use.any() else float("nan"),
        snr_bins=bins,
    )


def pooled(rows, key, fn=np.nanmedian):
    v = np.array([r[key] for r in rows], float)
    return float(fn(v)) if np.isfinite(v).any() else float("nan")


def summarise(case, rows):
    used = [r for r in rows if r["use"] > 0]
    s = dict(
        case=case,
        snap_med=pooled(rows, "snap_med"), snap_p90=pooled(rows, "snap_p90"),
        trk_med=pooled(rows, "trk_med"), trk_p90=pooled(rows, "trk_p90"), nees=pooled(rows, "nees"),
        seeds_used=len(used), n_seeds=len(rows), use_mean=float(np.mean([r["use"] for r in rows])),
        use_max=float(max(r["use"] for r in rows)),
        use_maxdist=pooled(rows, "use_maxdist", np.nanmax),
        err=pooled(used, "err") if used else float("nan"),
        sign=pooled(used, "sign") if used else float("nan"),
        min_dist=pooled(rows, "min_dist"),
        snr_bins={b: pooled([dict(x=r["snr_bins"][b]) for r in rows], "x") for b in rows[0]["snr_bins"]},
        ends={e: sum(r["end"] == e for r in rows) for e in sorted({r["end"] for r in rows})},
    )
    return s


def fmt(x, f="{:.0f}"):
    return "—" if not np.isfinite(x) else f.format(x)


def report(summ):
    out = []
    p = out.append
    p("GS and onboard metrics (medians over seeds unless noted)")
    p("| case | GS fix med / p90 m | GS track med / p90 m | NEES | onboard seeds used | usable mean / max % "
      "| max usable dist m | steer err ° | el sign % | closest approach m | ends |")
    p("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in summ:
        ends = ", ".join(f"{k} {v}" for k, v in s["ends"].items())
        p(f"| {s['case']} | {fmt(s['snap_med'], '{:.1f}')} / {fmt(s['snap_p90'], '{:.1f}')} "
          f"| {fmt(s['trk_med'], '{:.1f}')} / {fmt(s['trk_p90'], '{:.1f}')} | {fmt(s['nees'], '{:.2f}')} "
          f"| {s['seeds_used']} / {s['n_seeds']} | {100 * s['use_mean']:.1f} / {100 * s['use_max']:.1f} "
          f"| {fmt(s['use_maxdist'])} | {fmt(s['err'], '{:.1f}')} | {fmt(100 * s['sign'])} "
          f"| {fmt(s['min_dist'])} | {ends} |")
    p("")
    p("Effective per-line SNR 10 lg(N Σ s_n) (dB), median per true-distance bin (gate 12 dB)")
    bins = list(summ[0]["snr_bins"])
    p("| case | " + " | ".join(f"{b} m" for b in bins) + " |")
    p("|---|" + "---|" * len(bins))
    for s in summ:
        p(f"| {s['case']} | " + " | ".join(fmt(s["snr_bins"][b], "{:.1f}") for b in bins) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--time", type=float, default=120.0)
    ap.add_argument("--anc", type=float, default=None,
                    help="base noise_cancellation_db (dB); default = SimConfig (15)")
    ap.add_argument("--json", default="sensitivity_runs.json", help="output json name (in paper/results/)")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    cases = a.cases.split(",")
    jobs = [(c, s, a.time, a.anc) for c in cases for s in seeds]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(run_seed, jobs))
    summ = [summarise(c, [r for r in rows if r["case"] == c]) for c in cases]
    print(report(summ))
    common.results_path(a.json).write_text(json.dumps(dict(args=vars(a), rows=rows, summary=summ),
                                                           indent=1, default=float))


if __name__ == "__main__":
    main()
