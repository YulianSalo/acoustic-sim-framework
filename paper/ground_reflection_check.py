"""Ground-reflection factor of the model vs a specular image-source reference (paper Sec. 4.7).

Model: propagation.multipath_pressure_factor sums up to 8 single-bounce paths from ground points at
t = 0.05 … 0.95 of the horizontal track, each R(θ)·(r_d/r_tot)·e^{ikΔr} (Delany-Bazley R, σ_e 200 kPa
s m⁻²), clipped to [0.01, 6]. Reference: one specular reflection (image source) over flat ground,
same Delany-Bazley plane-wave R. Flat terrain (z_g = 0). The band-mean difference is the "about
3 dB too high" of the paper.

Output: markdown table on stdout (reference copy: results/ground_reflection_check.out).
Run time ≈ 5 s:
  python paper/ground_reflection_check.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401  (repository root on sys.path)
from acoustic_tracking.environment import propagation as P  # noqa: E402


class Flat:
    def terrain_z(self, x, y):
        return 0.0


T, C = Flat(), P.SOUND_SPEED


def specular(f, src, obs):
    rd = np.linalg.norm(obs - src)
    rr = np.linalg.norm(obs - src * np.array([1, 1, -1]))
    g = np.arctan2(src[2] + obs[2], np.linalg.norm((obs - src)[:2]))
    k = 2 * np.pi * f / C
    return abs(1 + P._reflection_coefficient(f, g) * (rd / rr) * np.exp(1j * k * (rr - rd))) ** 2


def db(x):
    return 10 * np.log10(x)


print("| Path | code, band mean dB | specular, band mean dB | difference dB | code − specular per 1 Hz, p10 / p90 dB | code at the 6.0 clip |")
print("|---|---|---|---|---|---|")
fs = np.arange(380.0, 1950.0, 1.0)
for name, src, obs in (("GS 5 m, source 200 m, 0.5 km", [0, 0, 200], [500, 0, 5]),
                       ("GS 5 m, source 200 m, 1 km", [0, 0, 200], [1000, 0, 5]),
                       ("GS 5 m, source 200 m, 2 km", [0, 0, 200], [2000, 0, 5]),
                       ("airborne 175 m, source 200 m, 300 m", [0, 0, 200], [300, 0, 175]),
                       ("airborne 175 m, source 200 m, 1 km", [0, 0, 200], [1000, 0, 175])):
    s, o = np.array(src, float), np.array(obs, float)
    a = np.array([P.multipath_pressure_factor(T, f, s, o) for f in fs])
    b = np.array([specular(f, s, o) for f in fs])
    d = db(a) - db(b)
    print(f"| {name} | {db(a.mean()):.1f} | {db(b.mean()):.1f} | {db(a.mean()) - db(b.mean()):+.1f} | "
          f"{np.percentile(d, 10):+.1f} / {np.percentile(d, 90):+.1f} | {100 * np.mean(a >= 5.999):.0f} % |")
