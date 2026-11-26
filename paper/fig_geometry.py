"""Paper Fig. 3: propagation geometry of the terrain terms, drawn with the model's own functions.

(a) Path with LOS: direct path r_d and the candidate ground-reflection points of
    ``propagation._reflection_candidates`` (8 points at 0.05 … 0.95 of the track), with the sub-path
    LOS test ``_los_clear``; one used point labelled with r_1, r_2 and the grazing angle (Eq. 19).
(b) Path without LOS: obstruction height h_obs (``terrain.check_los``: largest terrain excess above
    the path), edge distances d_1, d_2, diffracted path over the edge (Eqs. 17–18).
Synthetic terrain (a hill on a slope) for illustration; heights as in the scenarios.

Output: figures/fig1_geometry.{png,pdf}. Run time ≈ 5 s:
  python paper/fig_geometry.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (repository root on sys.path)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from acoustic_tracking.environment import propagation as P  # noqa: E402
from acoustic_tracking.environment.terrain import check_los  # noqa: E402

OUT = common.FIGURES


class Profile:
    """Terrain z_g(x) along the x axis (y ignored)."""

    def __init__(self, fn):
        self.fn = fn

    def terrain_z(self, x, y):
        return float(self.fn(x))


def panel_los(ax):
    ter = Profile(lambda x: 400 + 0.003 * x)        # gentle slope up to the station
    src = np.array([0.0, 0.0, 400 + 200.0])          # h_s = 200 m
    obs = np.array([2000.0, 0.0, ter.terrain_z(2000.0, 0) + 5.0])   # station, 5 m AGL
    x = np.linspace(-100, 2100, 400)
    zg = np.array([ter.terrain_z(v, 0) for v in x])
    ax.fill_between(x, 330, zg, color="#c9b99a", lw=0)
    ax.plot(x, zg, color="#6b5a3e", lw=1)
    ax.plot([src[0], obs[0]], [src[2], obs[2]], color="C3", lw=1.8, label="direct path, length $r_d$")
    used = []
    for p_r in P._reflection_candidates(ter, src, obs):
        ok = P._los_clear(ter, src, p_r) and P._los_clear(ter, p_r, obs)
        ax.plot(p_r[0], p_r[2], "o" if ok else "x", color="C0" if ok else "C7", ms=5, zorder=5)
        if ok:
            used.append(p_r)
            ax.plot([src[0], p_r[0], obs[0]], [src[2], p_r[2], obs[2]], color="C0", lw=0.5, alpha=0.35)
    print(f"(a) used reflection points: {len(used)} of 8")
    b = used[len(used) // 2]
    ax.plot([src[0], b[0], obs[0]], [src[2], b[2], obs[2]], color="C0", ls="--", lw=1.4,
            label="reflected path via point $b$")
    ax.text((src[0] + b[0]) / 2 - 40, (src[2] + b[2]) / 2 - 30, "$r_{1,b}$", fontsize=10, color="C0")
    ax.text((obs[0] + b[0]) / 2 - 20, (obs[2] + b[2]) / 2 + 8, "$r_{2,b}$", fontsize=10, color="C0")
    ax.text(b[0] - 120, b[2] + 6, r"$\theta_{g,b}$", fontsize=10)
    ax.text(b[0] - 25, b[2] - 22, "$b$", fontsize=10, color="C0")
    for p, lab, dx in ((src, "$h_s$", -75), (obs, "$h_o$", 45)):
        g = ter.terrain_z(p[0], 0)
        ax.annotate("", (p[0] - 20 if dx < 0 else p[0] + 25, g), (p[0] - 20 if dx < 0 else p[0] + 25, p[2]),
                    arrowprops=dict(arrowstyle="<->", lw=0.8))
        ax.text(p[0] + dx, (g + p[2]) / 2 if dx < 0 else p[2] + 10, lab, fontsize=10)
    ax.plot(*src[[0, 2]], "^", color="C1", ms=9, label="source (target UAV)")
    ax.plot(*obs[[0, 2]], "s", color="C2", ms=7, label="receiver (ground station)")
    ax.plot([], [], "o", color="C0", ms=5, label=f"candidate points ($N_b$ = 8), used: {len(used)}")
    ax.set_title("(a) Path with LOS: ground reflection (Eqs. 19–20)", fontsize=10)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_ylim(330, 640)
    ax.set_xlim(-150, 2150)


def panel_nlos(ax):
    ter = Profile(lambda x: 400 + 110 * np.exp(-((x - 1200) / 220) ** 2))
    src = np.array([0.0, 0.0, 400 + 160.0])
    obs = np.array([2000.0, 0.0, 400 + 5.0])
    clear, h_obs = check_los(ter, src, obs)
    assert not clear
    x = np.linspace(-100, 2100, 400)
    zg = np.array([ter.terrain_z(v, 0) for v in x])
    ax.fill_between(x, 330, zg, color="#c9b99a", lw=0)
    ax.plot(x, zg, color="#6b5a3e", lw=1)
    t = np.linspace(0, 1, 100)[1:-1]
    exc = [ter.terrain_z(*(src + ti * (obs - src))[:2]) - (src + ti * (obs - src))[2] for ti in t]
    k = int(np.argmax(exc))
    e = src + t[k] * (obs - src)                     # point on the path under the edge
    top = np.array([e[0], 0.0, ter.terrain_z(e[0], 0)])
    ax.plot([src[0], obs[0]], [src[2], obs[2]], color="C3", lw=1.5, ls=":", label="direct path (blocked), $r$")
    ax.plot([src[0], top[0], obs[0]], [src[2], top[2], obs[2]], color="C1", lw=1.5, label="diffracted path")
    ax.annotate("", (e[0] + 15, e[2]), (e[0] + 15, top[2]), arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax.text(e[0] + 35, (e[2] + top[2]) / 2 - 4, f"$h_{{obs}}$ = {h_obs:.0f} m", fontsize=9)
    for (a0, a1), lab, yy in (((src[0], e[0]), "$d_1$", 350), ((e[0], obs[0]), "$d_2$", 350)):
        ax.annotate("", (a0, yy), (a1, yy), arrowprops=dict(arrowstyle="<->", lw=0.8))
        ax.text((a0 + a1) / 2, yy + 5, lab, fontsize=9, ha="center")
    ax.plot(*src[[0, 2]], "^", color="C1", ms=9, label="source")
    ax.plot(*obs[[0, 2]], "s", color="C2", ms=7, label="receiver")
    r = float(np.linalg.norm(obs - src))
    nf = 2 * h_obs ** 2 * 600 / (P.SOUND_SPEED * r)
    ax.text(1080, 612, f"600 Hz: $N_F$ = {nf:.2f}, $A_{{diff}}$ = {P.barrier_attenuation_db(h_obs, 600, r):.1f} dB",
            fontsize=8)
    ax.set_title("(b) Path without LOS: knife-edge diffraction (Eqs. 17–18)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_ylim(330, 640)
    ax.set_xlim(-150, 2150)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    panel_los(a)
    panel_nlos(b)
    for x in (a, b):
        x.set_xlabel("Horizontal distance, m")
        x.grid(True, lw=0.3, alpha=0.5)
    a.set_ylabel("Altitude ASL, m")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig1_geometry.{ext}", dpi=200)


if __name__ == "__main__":
    main()
