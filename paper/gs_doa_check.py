"""Ground-station bearing model check (paper Sec. 6 and limitations: Gaussian bearing model).

The simulation's GS bearing is the true azimuth + N(0, sigma^2), sigma = doa_sigma_crb (per-line
SNR, 3-mic triangle, 0.5 deg floor, 45 deg cap); ``estimate_doa_gs`` returns zeros (|p| has no
phase), so no array processing runs. This script checks whether that Gaussian model describes
what the station array would deliver with real array processing:

Part 1. Bartlett beam pattern of the station triangle (--arm, default 0.23 m = GS_MIC_ARM: spacing
        0.40 m, alias-free below c/(2 d) = 431 Hz): PSL per engine line and for the 4-line sum.
        Line frequencies at --speed (default 40 m/s).
        The horizontal array cannot tell +el from -el, so the mirror lobe is excluded.
Part 2. Station per-line SNR and the code's sigma vs horizontal range: free field
        (``airborne_range_spectral.lines_at``: spreading + ISO 9613-1), source 200 m above a
        station at 5 m, L_W 111 dB, 40 m/s lines; ambient = ``station_doa_2d``'s model (wind at
        5 m AGL ~ 4.5 m/s, windscreen 15 dB, pink), 5 Hz bin, N = 1.
Part 3. Monte Carlo of ``estimate_doa_lines`` on the station geometry (Bartlett, N = 1, 4 best
        lines, diffuse ambient coherence), random azimuth, 300 trials per range: azimuth RMSE,
        median |error| and outliers (> 10 deg) against the code's sigma (paper: Gaussian model
        valid to 3 km from a station, outliers at 4 km).

Output: tables on stdout (reference copy: results/gs_doa_check.out, default options).
Run time ≈ 1 min:
  python paper/gs_doa_check.py [--part 1|2|3|all] [--lw 111] [--arm 0.23] [--speed 40]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (repository root on sys.path)

from airborne_range_spectral import lines_at as _lines_at  # noqa: E402
from acoustic_tracking.sensing.detection import doa_sigma_crb  # noqa: E402
from acoustic_tracking.sensing.mic_array import (GS_MIC_OFFSETS, SOUND_SPEED,  # noqa: E402
                                                 ambient_noise_spl, spl_to_intensity)
from acoustic_tracking.sensing.noise_spectrum import diffuse_coherence, pink_psd  # noqa: E402
from acoustic_tracking.sensing.simulated_sensor import _SCAN_UNIT, estimate_doa_lines  # noqa: E402

OFF = GS_MIC_OFFSETS
M = len(OFF)
BIN = 5.0
H_SRC = 200.0 - 5.0                                   # source above the station (m)
WIND_5M = 5.0 * (5.0 / 10.0) ** 0.14                  # power law, 5 m/s at 10 m
AMB_I = spl_to_intensity(max(ambient_noise_spl(WIND_5M) - 15.0, 0.0))
RANGES = (300, 600, 1000, 1500, 2000, 3000, 4000)
SPEED = 40.0                                          # source airspeed for the line frequencies (m/s)
ARM = 0.23


def lines_at(r, lw):
    return _lines_at(r, lw, SPEED)


def unit(az, el):
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def pattern(f, d0):
    k = 2 * math.pi * f / SOUND_SPEED
    return np.abs(np.exp(-1j * k * (_SCAN_UNIT - d0) @ OFF.T).sum(axis=1)) ** 2 / M ** 2


def psl(b, d0, ml_deg):
    """Peak sidelobe (dB) outside ml_deg of d0 and of its mirror (el -> -el)."""
    mirror = d0 * np.array([1, 1, -1])
    a1 = np.degrees(np.arccos(np.clip(_SCAN_UNIT @ d0, -1, 1)))
    a2 = np.degrees(np.arccos(np.clip(_SCAN_UNIT @ mirror, -1, 1)))
    side = b[(a1 > ml_deg) & (a2 > ml_deg)]
    return 10 * math.log10(max(side.max(), 1e-12))


def part1():
    sp = ARM * math.sqrt(3)
    print(f"PART 1. Station triangle (arm {ARM:.2f} m, spacing {sp:.2f} m): Bartlett PSL, look el 5/10/20 deg, az 0..345")
    print("   f Hz   main-lobe excl.   PSL median   PSL worst   (0 dB = a lobe as high as the true direction)")
    looks = [unit(math.radians(a), math.radians(e)) for a in range(0, 360, 15) for e in (5, 10, 20)]
    for f in [int(round(x)) for x, _ in lines_at(1000.0, 111.0)]:
        ml = min(60.0, math.degrees(0.6 * SOUND_SPEED / (f * sp)))   # ~ first-null half width
        v = [psl(pattern(f, d), d, ml) for d in looks]
        print(f"  {f:5d}   {ml:6.0f} deg       {np.median(v):7.1f}     {max(v):7.1f}")
    lines = [(f, i) for f, i in lines_at(1000.0, 111.0)]
    snr = np.array([i / (pink_psd(f, AMB_I) * BIN) for f, i in lines])
    top = np.argsort(snr)[::-1][:4]
    F = np.array([lines[i][0] for i in top])
    W = snr[top]
    v = []
    for d in looks:
        b = sum(w * pattern(f, d) for f, w in zip(F, W)) / W.sum()
        v.append(psl(b, d, 15.0))
    print(f"  4-line SNR-weighted sum (lines {np.round(F).astype(int).tolist()} Hz, weights at 1 km): "
          f"PSL median {np.median(v):.1f} dB, worst {max(v):.1f} dB")


def station_lines(r_h, lw):
    r = math.hypot(r_h, H_SRC)
    ls = lines_at(r, lw)
    snr = np.array([i / (pink_psd(f, AMB_I) * BIN) for f, i in ls])
    return ls, snr


def part2(lw):
    print(f"PART 2. Station per-line SNR and the code's sigma vs horizontal range (L_W {lw:.0f} dB, free field)")
    print("   range m   el deg   combined SNR dB   best line dB   code sigma deg (floor 0.5)   unclamped CRB deg")
    for r_h in (100, 300, 600, 1000, 1500, 2000, 3000, 4000, 5000):
        ls, snr = station_lines(r_h, lw)
        f = np.array([x[0] for x in ls])
        sig = math.degrees(doa_sigma_crb(snr, f, OFF))
        sig0 = math.degrees(doa_sigma_crb(snr, f, OFF, sigma_min_deg=1e-9))
        print(f"   {r_h:6d}   {math.degrees(math.atan2(H_SRC, r_h)):5.1f}    {10 * math.log10(snr.sum()):8.1f}"
              f"        {10 * math.log10(snr.max()):8.1f}        {sig:8.2f}                  {sig0:8.3f}")


def part3(lw, trials=300):
    print(f"PART 3. Monte Carlo: estimate_doa_lines on the station triangle (Bartlett, N = 1, 4 best lines), L_W {lw:.0f} dB")
    print("   range m   comb. SNR dB   code sigma deg   MC az RMSE deg   MC median |err| deg   outliers > 10 deg"
          "   RMSE without outliers")
    for r_h in RANGES:
        ls, snr = station_lines(r_h, lw)
        f = np.array([x[0] for x in ls])
        sig = math.degrees(doa_sigma_crb(snr, f, OFF))
        el = math.atan2(H_SRC, r_h)
        cov = {fr: pink_psd(fr, AMB_I) * BIN * diffuse_coherence(fr, OFF).astype(complex) for fr in f}
        rng = np.random.default_rng(11)
        err = []
        for _ in range(trials):
            az = rng.uniform(-math.pi, math.pi)
            d = unit(az, el)
            out = estimate_doa_lines(1000 * d, np.zeros(3), ls, lambda fr: cov[fr], 1, rng, offsets=OFF)
            err.append(math.degrees(math.remainder(math.atan2(out[1], out[0]) - az, 2 * math.pi)))
        err = np.abs(np.array(err))
        good = err[err <= 10]
        print(f"   {r_h:6d}     {10 * math.log10(snr.sum()):7.1f}       {sig:7.2f}         "
              f"{math.sqrt(np.mean(err ** 2)):7.2f}            {np.median(err):7.2f}            "
              f"{100 * np.mean(err > 10):5.1f} %            {math.sqrt(np.mean(good ** 2)) if good.size else float('nan'):6.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=("1", "2", "3", "all"))
    ap.add_argument("--lw", type=float, default=111.0)
    ap.add_argument("--arm", type=float, default=0.23, help="station triangle arm (m); code GS_MIC_ARM 0.23")
    ap.add_argument("--speed", type=float, default=40.0, help="source airspeed for the lines (m/s)")
    a = ap.parse_args()
    global OFF, SPEED, ARM
    SPEED, ARM = a.speed, a.arm
    ang = np.radians([0.0, 120.0, 240.0])
    OFF = np.array([[a.arm * math.cos(x), a.arm * math.sin(x), 0.0] for x in ang])
    print(f"source {SPEED:.0f} m/s, lines {[round(f) for f, _ in lines_at(1000.0, 111.0)]} Hz")
    print(f"station triangle arm {a.arm:.3f} m, spacing {a.arm * math.sqrt(3):.3f} m, "
          f"alias-free below {SOUND_SPEED / (2 * a.arm * math.sqrt(3)):.0f} Hz")
    if a.part in ("1", "all"):
        part1()
    if a.part in ("2", "all"):
        part2(a.lw)
    if a.part in ("3", "all"):
        part3(a.lw)


if __name__ == "__main__":
    main()
