"""Paper Fig. 4: ray-theory shadow distance r_s of a ground station (Sec. 4.9).

From the code (``atmosphere.shadow_distance``, AtmosphericProfile: flat ground, ISA lapse 6.5 K/km,
wind power law exponent 0.14 referenced at 10 m, wind from 270°). Station at 5 m AGL.

(a) r_s vs propagation direction relative to straight upwind (polar; no shadow beyond ±90°), wind
    2 / 5 / 10 m/s, source 150 and 250 m AGL; circle = 2 km station spacing.
(b) r_s straight upwind vs wind speed, source 150 / 200 / 250 m AGL; lapse-only value for reference.

Outputs: figures/fig_wind_shadow.{png,pdf}, figures/fig_wind_shadow.md (table of r_s).
Run time ≈ 10 s:
  python paper/fig_wind_shadow.py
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

from acoustic_tracking.environment import atmosphere as atm  # noqa: E402

OUT = common.FIGURES
GS_H = 5.0
WIND_FROM = 270.0          # wind from the west → straight upwind propagation = towards the west


def r_s(wind: float, src_h: float, rel_deg: float, lapse: float = 0.0065) -> float:
    """Shadow distance (m) for propagation at rel_deg from straight upwind."""
    a = atm.AtmosphericProfile(ground_elevation=0.0, wind_speed_ref=wind, wind_dir_deg=WIND_FROM,
                               temp_lapse_rate_K_per_m=lapse)
    theta = np.pi + np.radians(rel_deg)            # math angle of the propagation direction
    d = 3000.0 * np.array([np.cos(theta), np.sin(theta)])
    src = np.array([0.0, 0.0, src_h])
    obs = np.array([d[0], d[1], GS_H])
    return atm.shadow_distance(a, src, obs)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(10.0, 4.4))
    ax = fig.add_subplot(1, 2, 1, projection="polar")
    bx = fig.add_subplot(1, 2, 2)
    rel = np.linspace(-89.5, 89.5, 359)
    for wind, col in ((2.0, "C0"), (5.0, "C1"), (10.0, "C3")):
        for h, ls in ((150.0, "-"), (250.0, "--")):
            rs = np.array([r_s(wind, h, x) for x in rel]) / 1000
            ax.plot(np.radians(rel), np.minimum(rs, 8.0), color=col, ls=ls,
                    label=f"wind {wind:.0f} m s⁻¹, source {h:.0f} m")
    ax.plot(np.linspace(0, 2 * np.pi, 361), np.full(361, 2.0), color="k", lw=0.8, ls=":")
    ax.text(np.radians(160), 2.7, "2 km spacing", fontsize=7, ha="center")
    ax.text(np.radians(180), 5.0, "no shadow\n(downwind half)", fontsize=7, ha="center", color="C7")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0, 8)
    ax.set_rticks([2, 4, 6, 8])
    ax.set_rlabel_position(200)
    ax.set_yticklabels(["2", "4", "6", "8 km"], fontsize=7)
    ax.set_xticks(np.radians([0, 45, 90, 135, 180, 225, 270, 315]))
    ax.set_xticklabels(["upwind", "45°", "cross", "", "downwind", "", "cross", "45°"], fontsize=7)
    ax.set_title("(a) Shadow distance vs direction (station 5 m AGL)", fontsize=10, pad=14)
    ax.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(-0.25, -0.18))

    w = np.linspace(0.5, 12.0, 47)
    for h, col in ((150.0, "C0"), (200.0, "C2"), (250.0, "C3")):
        bx.plot(w, [r_s(x, h, 0.0) / 1000 for x in w], color=col, label=f"source {h:.0f} m AGL")
        lapse_only = r_s(0.0, h, 0.0) / 1000
        bx.axhline(lapse_only, color=col, ls=":", lw=0.8)
    bx.text(0.6, r_s(0.0, 250.0, 0.0) / 1000 + 0.1, "dotted: lapse only (no wind)", fontsize=7)
    bx.axhline(2.0, color="k", lw=0.8, ls="--")
    bx.text(0.6, 2.1, "station spacing 2 km", fontsize=7)
    bx.set_xlabel("Wind speed at 10 m, m s⁻¹")
    bx.set_ylabel("Shadow distance r_s straight upwind, km")
    bx.set_ylim(0, 8)
    bx.set_xlim(0, 12)
    bx.grid(True, lw=0.3, alpha=0.5)
    bx.legend(fontsize=7, loc="center right")
    bx.set_title("(b) Upwind shadow distance vs wind speed", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_wind_shadow.{ext}", dpi=200)

    md = ["# Shadow distance r_s (km), station 5 m AGL, ISA lapse, wind from 270° (figure data)\n",
          "| wind (m/s @10 m) | source AGL | upwind 0° | 30° | 45° | 60° | 80° | 90° (cross) |",
          "|---|---|---|---|---|---|---|---|"]
    for wind in (2.0, 5.0, 10.0):
        for h in (150.0, 250.0):
            cells = []
            for x in (0.0, 30.0, 45.0, 60.0, 80.0, 90.0):
                v = r_s(wind, h, x)
                cells.append("none" if not np.isfinite(v) else f"{v / 1000:.1f}")
            md.append(f"| {wind:.0f} | {h:.0f} m | " + " | ".join(cells) + " |")
    md.append(f"\nLapse only (no wind): source 150 m {r_s(0.0, 150.0, 0.0) / 1000:.1f} km, "
              f"250 m {r_s(0.0, 250.0, 0.0) / 1000:.1f} km.")
    (OUT / "fig_wind_shadow.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
