"""Spatial aliasing of the onboard pyramid array (paper Sec. 6, aliasing paragraph).

The rule "pair spacing <= lambda/2" (0.283 m -> 606 Hz, 0.4 m -> 429 Hz) is the worst case
(grating lobe at endfire). This script measures what the simulation's estimator sees:

Part 1. Bartlett beam pattern of the pyramid (``array_offsets()``: 4 mics on the diagonals at
        0.2 m, centre mic +0.2 m) on the estimator's scan grid (az 2 deg, el -60..88 deg):
        half-power beamwidth and peak sidelobe level (PSL, outside the main lobe) vs frequency,
        median and worst over look directions (az 0..345 deg, el 0/10/20/30 deg); and the PSL of
        the SNR-weighted incoherent sum over the lines used by ``estimate_doa_lines``.
Part 2. Monte Carlo of ``estimate_doa_lines`` (Bartlett, N = 1, coloured noise of
        NoiseSpectrumModel at 40 m/s, rotors on), random azimuth, el 5 and 20 deg, 300 trials:
        all lines vs only lines < 606 Hz vs only lines < 429 Hz, at the SAME source and range
        (the subset drops lines, so its combined SNR is lower). Outliers = error > 10 deg.
Line sets: A = four lines of [3] Fig. 2b (347/520/694/1041 Hz, the set of onboard_gate.py);
        B = the model's PistonEngineSignature at 39 m/s (11 shaft-order lines 391-1758 Hz).

Output: tables on stdout (reference copy: results/aliasing_check.out). Run time ≈ 70 s:
  python paper/aliasing_check.py [--part 1|2|all]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401  (repository root on sys.path)

from acoustic_tracking.sensing.mic_array import SOUND_SPEED, array_offsets  # noqa: E402
from acoustic_tracking.sensing.noise_spectrum import NoiseSpectrumModel  # noqa: E402
from acoustic_tracking.sensing.simulated_sensor import _SCAN_UNIT, estimate_doa_lines  # noqa: E402
from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature  # noqa: E402

OFF = array_offsets()
M = len(OFF)
SETS = {
    "A [3] Fig.2b": (np.array([347.0, 520.0, 694.0, 1041.0]), np.array([0.66, 1.00, 0.46, 0.80]) ** 2),
    # code signature at 39 m/s: line weights (power share) of PistonEngineSignature
    "B code sig.": tuple(np.array(c) for c in zip(*PistonEngineSignature().spectral_lines(39.0))),
}
LIMITS = (("all", np.inf), ("< 606 Hz", 606.0), ("< 429 Hz", 429.0))


def unit(az, el):
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def pattern(f, d0):
    """Normalised Bartlett pattern |a(u)^H a(u0)|^2 / M^2 on the scan grid (1 at u0)."""
    k = 2 * math.pi * f / SOUND_SPEED
    ph = np.exp(-1j * k * (_SCAN_UNIT - d0) @ OFF.T)          # a(u)^* a(u0) per mic
    return np.abs(ph.sum(axis=1)) ** 2 / M ** 2


def lobe_stats(b, d0):
    """(HPBW deg, PSL dB): main lobe = connected cone around d0 until the pattern first
    falls below 0.5 (half width taken from the angular profile); PSL outside 2x that cone."""
    ang = np.degrees(np.arccos(np.clip(_SCAN_UNIT @ d0, -1, 1)))
    edges = np.arange(0, 181, 2.0)
    idx = np.digitize(ang, edges)
    prof = np.array([b[idx == i].mean() if np.any(idx == i) else np.nan for i in range(1, len(edges))])
    below = np.where(prof < 0.5)[0]
    half = edges[below[0]] if below.size else 180.0
    # first null / minimum of the profile after the half-power point bounds the main lobe
    after = prof[below[0]:] if below.size else prof[-1:]
    j = int(np.nanargmin(after[: max(1, int(60 / 2))])) + (below[0] if below.size else 0)
    ml = max(edges[j], half)
    side = b[ang > ml]
    psl = 10 * math.log10(max(side.max(), 1e-12)) if side.size else -np.inf
    return 2 * half, psl


def part1():
    print("PART 1. Bartlett pattern of the pyramid array (scan grid of estimate_doa_lines)")
    print("  single line: HPBW (deg) and PSL (dB) vs frequency, over look directions az 0..345, el 0/10/20/30")
    print("   f Hz   HPBW med   PSL med   PSL worst   share of looks with PSL > -3 dB")
    looks = [unit(math.radians(a), math.radians(e)) for a in range(0, 360, 15) for e in (0, 10, 20, 30)]
    for f in (300, 350, 400, 430, 500, 520, 606, 700, 800, 900, 1041, 1200, 1400, 1600):
        st = np.array([lobe_stats(pattern(f, d), d) for d in looks])
        print(f"  {f:5d}   {np.median(st[:, 0]):7.0f}   {np.median(st[:, 1]):7.1f}   {st[:, 1].max():7.1f}"
              f"      {100 * np.mean(st[:, 1] > -3):5.1f} %")
    print("  multi-line SNR-weighted sum (as estimate_doa_lines at equal noise): PSL med / worst (dB)")
    for name, (F, W) in SETS.items():
        for lab, lim in LIMITS:
            keep = F < lim
            if not keep.any():
                continue
            st = []
            for d in looks:
                b = sum(w * pattern(f, d) for f, w in zip(F[keep], W[keep])) / W[keep].sum()
                st.append(lobe_stats(b, d))
            st = np.array(st)
            print(f"    {name:13s} {lab:9s} lines {np.round(F[keep]).astype(int).tolist()}: "
                  f"HPBW {np.median(st[:, 0]):4.0f} deg, PSL {np.median(st[:, 1]):6.1f} / {st[:, 1].max():6.1f} dB")


def part2(trials=300):
    print("PART 2. Monte Carlo of estimate_doa_lines (Bartlett, N = 1, coloured noise, 40 m/s, rotors on)")
    print("  x = combined per-line SNR of ALL lines of the set (same source and range for every subset)")
    nm = NoiseSpectrumModel()
    for name, (F, W) in SETS.items():
        covs = [nm.covariance(f, 40.0, 5.0, OFF, 5.0) for f in F]
        sig2 = np.array([np.real(np.trace(q)) / M for q in covs])
        # per-line SNR share at equal emitted weight: weight / noise PSD at the line
        share = W / sig2
        share = share / share.sum()
        print(f"  set {name}: lines {F.astype(int).tolist()}, SNR share {np.round(share, 2).tolist()}")
        print("   SNR all  subset     sub SNR   outl el5  outl el20  med err el5/el20  RMSE(no outl) el5/el20")
        for snr_db in (6.0, 9.0, 12.0, 15.0, 18.0, 21.0):
            s = share * 10 ** (snr_db / 10)
            for lab, lim in LIMITS:
                keep = F < lim
                if not keep.any():
                    continue
                lines = [(f, si * sg) for f, si, sg, k in zip(F, s, sig2, keep) if k]
                sub_db = 10 * math.log10(s[keep].sum())
                res = []
                for el_deg in (5.0, 20.0):
                    rng = np.random.default_rng(7)
                    err = []
                    for _ in range(trials):
                        az = rng.uniform(-math.pi, math.pi)
                        d = unit(az, math.radians(el_deg))
                        out = estimate_doa_lines(1000 * d, np.zeros(3), lines,
                                                 lambda f: covs[int(np.argmin(abs(F - f)))], 1, rng,
                                                 offsets=OFF)
                        err.append(math.degrees(math.acos(float(np.clip(out @ d, -1, 1)))))
                    err = np.array(err)
                    good = err[err <= 10]
                    res.append((100 * np.mean(err > 10), np.median(err),
                                math.sqrt(np.mean(good ** 2)) if good.size else float("nan")))
                print(f"   {snr_db:5.0f}  {lab:9s}  {sub_db:7.1f}   {res[0][0]:6.1f} %  {res[1][0]:6.1f} %"
                      f"   {res[0][1]:5.1f} / {res[1][1]:5.1f}      {res[0][2]:5.1f} / {res[1][2]:5.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=("1", "2", "all"))
    a = ap.parse_args()
    if a.part in ("1", "all"):
        part1()
    if a.part in ("2", "all"):
        part2()


if __name__ == "__main__":
    main()
