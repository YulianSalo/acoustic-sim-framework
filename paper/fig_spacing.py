"""Paper Fig. 12: ground-station tracker error vs station spacing.

Reads the per-seed results of the spacing sweep (results/gs_spacing_<m>.json, from
`gs_tracker_eval.py --seeds 1-10 --time 120 --lw 111 --spacing <m> --json gs_spacing_<m>.json`)
and plots the median over seeds of the per-seed median and p90 horizontal tracker error, the
per-seed medians, and the failed runs.

Failure = NEES mean > 5 or per-seed p90 > 1 km (one rule for the figure and Table gs_sens).

Inputs: results/gs_spacing_{2000,2500,3000,3500,4000,5000}.json (shipped)
Output: figures/fig_spacing.{png,pdf}; prints the table. Run time ≈ 2 s:
  python paper/fig_spacing.py
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = common.FIGURES
SPACINGS = (2000, 2500, 3000, 3500, 4000, 5000)
MAIN = 2000
YMAX = 1000.0  # m; per-seed values above are drawn at the top edge with their value


def failed(r: dict) -> bool:
    return r["nees_mean"] > 5.0 or r["trk_p90"] > 1000.0


def load() -> list[dict]:
    rows = []
    for s in SPACINGS:
        runs = json.loads((common.RESULTS / f"gs_spacing_{s}.json").read_text())
        rows.append({
            "s_km": s / 1000.0,
            "med": st.median(r["trk_med"] for r in runs),
            "p90": st.median(r["trk_p90"] for r in runs),
            "seed_med": [r["trk_med"] for r in runs],
            "fail": [r["seed"] for r in runs if failed(r)],
            "n": len(runs),
        })
    return rows


def main() -> None:
    rows = load()
    print("| Spacing (km) | Tracker med / p90 (m) | Failed seeds |")
    print("|---|---|---|")
    for r in rows:
        print(f"| {r['s_km']:.1f} | {r['med']:.0f} / {r['p90']:.0f} | {len(r['fail'])} {r['fail'] or ''} |")

    x = [r["s_km"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.axvspan(MAIN / 1000 - 0.08, MAIN / 1000 + 0.08, color="0.85", lw=0, zorder=0)
    ax.text(MAIN / 1000, YMAX * 0.97, "main\ncase", ha="center", va="top", fontsize=7, color="0.35")

    for r in rows:
        ys = [min(v, YMAX) for v in r["seed_med"]]
        ax.scatter([r["s_km"]] * len(ys), ys, s=10, color="0.55", alpha=0.7, lw=0, zorder=2)
        for v in r["seed_med"]:
            if v > YMAX:
                ax.annotate(f"{v / 1000:.1f} km", (r["s_km"], YMAX), xytext=(4, -10),
                            textcoords="offset points", fontsize=7, color="0.35")
    ax.plot(x, [r["med"] for r in rows], "-o", color="C0", lw=2, ms=6, zorder=3, label="median")
    ax.plot(x, [r["p90"] for r in rows], "--s", color="C1", lw=2, ms=6, zorder=3, label="90th percentile")
    ax.scatter([], [], s=10, color="0.55", label="median of each run (seed)")

    for r in rows:
        ax.text(r["s_km"], -0.075 * YMAX, f"{len(r['fail'])}/{r['n']}", ha="center", va="top",
                fontsize=7, color="C3" if r["fail"] else "0.35", clip_on=False)
    ax.text(1.62, -0.075 * YMAX, "failed:", ha="left", va="top", fontsize=7, color="0.35", clip_on=False)

    ax.set_xlim(1.6, 5.2)
    ax.set_ylim(0, YMAX)
    ax.set_xticks(x)
    ax.set_xlabel("Station spacing (corner–centre), km", labelpad=14)
    ax.set_ylabel("Horizontal tracker error, m")
    ax.grid(axis="y", color="0.9", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0.2, 1.0), fontsize=8, frameon=False)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_spacing.{ext}", dpi=200)
    print(f"wrote {OUT / 'fig_spacing.png'}")


if __name__ == "__main__":
    main()
