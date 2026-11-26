"""Array gain of the 5-mic pyramid against the onboard noise field, and beamformer RMSE vs CRB.

Paper Sec. 6.3: the Bartlett beamformer has an array gain of 4.5–7 dB against the coherent rotor
residue (3.5 dB at the worst azimuth), against 7 dB in white noise; a processor that knows the
noise coherence (MVDR) reaches 6–11 dB (Part 1).

Part 1: Bartlett (M²/aᴴΓa) and MVDR (aᴴΓ⁻¹a) gain at engine-line frequencies, airspeed 20/40/80
        m/s, rotor coherent fraction ρ = 0 / 0.5 / 1, look elevation 5°, mean and minimum over azimuth.
Part 2: Monte Carlo azimuth RMSE of estimate_doa_lines (Bartlett, Capon) vs the stochastic CRB
        (detection.doa_crb) in the coloured noise at 40 m/s, N = 1 and 5 snapshots.
Part 4: run_scenario, L_W 111 dB, seeds 1-10, 120 s, default configuration (pyramid array, MEMS
        self-noise 25 dB(A), AOP 130 dB, attitude error 1°): share of informative steps, onboard
        σ_az / σ_el, maximum SPL at the array and microphone overload count (needs the SRTM tile).

Output: tables on stdout (reference copy: results/array_gain_check.out, parts 1 and 2).
Run time: parts 1-2 ≈ 1 min; part 4 ≈ 2 min.
  python paper/array_gain_check.py [--part 1,2,4] [--seeds 1-10]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (repository root on sys.path)

from acoustic_tracking.sensing.detection import array_gains_db, doa_crb  # noqa: E402
from acoustic_tracking.sensing.mic_array import MIC_OFFSETS  # noqa: E402
from acoustic_tracking.sensing.noise_spectrum import NoiseSpectrumModel  # noqa: E402
from acoustic_tracking.sensing.simulated_sensor import estimate_doa_lines  # noqa: E402

M = len(MIC_OFFSETS)
FREQS = (347.0, 520.0, 694.0, 1041.0)        # shaft orders 4, 6, 8, 12 of [6] Fig. 2b
WIND = 5.0
BIN = 5.0


def gamma(nm: NoiseSpectrumModel, f: float, v: float) -> np.ndarray:
    q = nm.covariance(f, v, WIND, MIC_OFFSETS, BIN)
    return q / (np.real(np.trace(q)) / M)


def part1() -> None:
    print("Part 1. Array gain (dB) toward el = 5 deg; mean [min] over 36 azimuths. White noise: "
          f"{10 * math.log10(M):.1f} dB.")
    azs = np.radians(np.arange(0, 360, 10))
    el = math.radians(5.0)
    print(f"{'rho':>4} {'v m/s':>6} {'f Hz':>6}  {'rotor %':>7}  {'Bartlett':>14}  {'MVDR':>14}")
    for rho in (0.0, 0.5, 1.0):
        nm = NoiseSpectrumModel(rotor_coherent_fraction=rho)
        for v in (20.0, 40.0, 80.0):
            for f in FREQS:
                g = gamma(nm, f, v)
                ag = np.array([array_gains_db(g, MIC_OFFSETS, f, az, el) for az in azs])
                p = nm.psd(np.array([f]), v, WIND)
                rot = 100 * p["rotor"][0] / p["total"][0]
                print(f"{rho:4.1f} {v:6.0f} {f:6.0f}  {rot:7.0f}  "
                      f"{ag[:, 0].mean():6.1f} [{ag[:, 0].min():5.1f}]  {ag[:, 1].mean():6.1f} [{ag[:, 1].min():5.1f}]")


def part2(trials: int = 300) -> None:
    print("\nPart 2. Azimuth RMSE (deg) of estimate_doa_lines vs the CRB, one line, v = 40 m/s, "
          f"el = 10 deg, {trials} trials; s = per-microphone per-bin SNR.")
    print(f"{'rho':>4} {'f Hz':>6} {'N':>3} {'s dB':>5}  {'CRB':>6}  {'Bartlett':>8}  {'Capon':>6}")
    el, az0 = math.radians(10.0), math.radians(31.0)
    d_hat = np.array([math.cos(el) * math.cos(az0), math.cos(el) * math.sin(az0), math.sin(el)])
    for rho in (0.0, 1.0):
        nm = NoiseSpectrumModel(rotor_coherent_fraction=rho)
        for f in (347.0, 694.0):
            g = gamma(nm, f, 40.0)
            for n in (1, 5):
                for s_db in (0.0, 10.0):
                    s = 10 ** (s_db / 10)
                    crb, _ = doa_crb([s], [f], [g], MIC_OFFSETS, az0, el, n_snap=n,
                                     sigma_min_deg=1e-9, sigma_max_deg=180.0)
                    out = []
                    for mode in ("bartlett", "capon"):
                        rng = np.random.default_rng(7)
                        e = []
                        for _ in range(trials):
                            d = estimate_doa_lines(1000 * d_hat, np.zeros(3), [(f, s)],
                                                   lambda _f, _g=g: _g, n, rng, mode=mode)
                            e.append(math.remainder(math.atan2(d[1], d[0]) - az0, 2 * math.pi))
                        out.append(math.degrees(math.sqrt(np.mean(np.square(e)))))
                    print(f"{rho:4.1f} {f:6.0f} {n:3d} {s_db:5.0f}  {math.degrees(crb):6.1f}  "
                          f"{out[0]:8.1f}  {out[1]:6.1f}")


def run_seed_hw(args):
    seed, max_time = args
    from acoustic_tracking.environment.terrain import load_terrain
    from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature
    from terrain_uav_poc.simulation import SimConfig, run_scenario, scenario_half_size, setup_scenario
    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=max_time,
                    engine_signature=PistonEngineSignature(source_lw_db=111.0))
    with contextlib.redirect_stdout(io.StringIO()):
        terrain = load_terrain(common.terrain_tile(), half_size_m=scenario_half_size(cfg))
        r = run_scenario(terrain, cfg, setup_scenario(terrain, cfg, rng_seed=seed))
    saz, sel = np.degrees(r.doa_sigma_log), np.degrees(r.doa_sigma_el_log)
    info = saz < 44.99
    return dict(seed=seed, steps=len(saz), info=float(info.mean()),
                saz=float(np.median(saz[info])) if info.any() else float("nan"),
                sel=float(np.median(sel[info])) if info.any() else float("nan"),
                spl_max=float(np.max(r.array_spl_log)), over=int(np.sum(r.mic_overload_log)))


def part4(seeds, max_time: float = 120.0) -> None:
    print(f"\nPart 4. Pyramid array (h = 0.2 m) + hardware defaults (self-noise 25 dB(A), AOP 130 dB, "
          f"attitude 1 deg), L_W 111 dB, {max_time:.0f} s. σ medians over informative steps.")
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run_seed_hw, [(s, max_time) for s in seeds]))
    print(f"{'seed':>4} {'steps':>5} {'info %':>6} {'σaz deg':>7} {'σel deg':>7} {'max SPL dB':>10} {'overload':>8}")
    for r in res:
        print(f"{r['seed']:4d} {r['steps']:5d} {100 * r['info']:6.1f} {r['saz']:7.1f} {r['sel']:7.1f} "
              f"{r['spl_max']:10.1f} {r['over']:8d}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="1,2")
    ap.add_argument("--seeds", default="1-10")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    parts = {p.strip() for p in a.part.split(",")}
    if "1" in parts:
        part1()
    if "2" in parts:
        part2()
    if "4" in parts:
        part4(seeds)


if __name__ == "__main__":
    main()
