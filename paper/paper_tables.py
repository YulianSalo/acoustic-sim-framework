"""Paper tables from the cached simulation results: airborne, gs_tt (row 3), gs_sens, height.

Reads only files in paper/results/ (shipped; regenerate with `make -C paper results`):
  Table airborne  sensitivity_runs.json (--anc 5; cases base_111/120/130, 130_anc0, 130_anc15,
                  130_tau1, 130_tau2, 130_stopped), sensitivity_runs_turbulence.json
                  (130_stopped_cn2e-7)
  Table gs_tt     gs_tracker_main.json (row "travel time; retarded-time tracker"). The rows "no
                  travel time in the simulation" and "travel time; tracker without the
                  retarded-time model" come from earlier development versions of the code and are
                  not reproducible with this release (see paper/README.md).
  Table gs_sens   gs_tracker_main.json, sensitivity_runs.json (120 / 130 dB, floor 2°),
                  gs_floor_1deg.json, gs_floor_5deg.json, gs_spacing_<m>.json, gs_mast_10m.json,
                  gs_target_speed_50.json (or, if absent, the per-seed table of
                  gs_target_speed_50.out), sensitivity_runs_turbulence.json (111_cn2e-7). The
                  wind-shadow off / on row comes from earlier development versions of the code and
                  is not reproducible with this release.
  Table height    gs_height_111dB.json (cases A, B, B1, B2, C, D); text value for case D with the
                  emission-time range and height: gs_height_111dB_both.json

Statistics: median over the 10 seeds of the per-seed median / p90 horizontal tracker error (m,
after 10 s; seeds without tracker output are ignored); failure = per-seed NEES mean > 5 or per-seed
p90 > 1 km (as fig_spacing.py).

Output: markdown tables on stdout. Run time < 1 s:
  python paper/paper_tables.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

R = common.RESULTS
SPACINGS = (2500, 3000, 3500, 4000, 5000)


def med(values) -> float:
    """Median ignoring NaN (a seed without tracker output), as gs_tracker_eval.py."""
    return float(np.nanmedian(np.asarray(list(values), float)))


def load(name: str):
    return json.loads((R / name).read_text())


def failed(nees: float, p90: float) -> bool:
    return nees > 5.0 or p90 > 1000.0


def gs_runs(name: str) -> tuple[float, float, int]:
    """(median of per-seed median, median of per-seed p90, failures) from a gs_tracker_eval JSON."""
    rows = load(name)
    return (med(r["trk_med"] for r in rows), med(r["trk_p90"] for r in rows),
            sum(failed(r["nees_mean"], r["trk_p90"]) for r in rows))


def gs_runs_from_out(name: str) -> tuple[float, float, int]:
    """Same as gs_runs from the markdown table printed by gs_tracker_eval.py (integer metres)."""
    mds, p90, nees = [], [], []
    for line in (R / name).read_text().splitlines():
        m = re.match(r"\| (\d+) \| \d+ \| [\d.]+ / [\d.]+ \| ([\d.]+) / ([\d.]+) \| [\d.]+ % \| ([\d.]+) \|", line)
        if m:
            mds.append(float(m[2]))
            p90.append(float(m[3]))
            nees.append(float(m[4]))
    return med(mds), med(p90), sum(failed(n, p) for n, p in zip(nees, p90))


def sens_case(data: dict, case: str) -> tuple[float, float, int]:
    s = next(x for x in data["summary"] if x["case"] == case)
    rows = [r for r in data["rows"] if r["case"] == case]
    return s["trk_med"], s["trk_p90"], sum(failed(r["nees"], r["trk_p90"]) for r in rows)


def mp(v: tuple) -> str:
    return f"{v[0]:.0f} / {v[1]:.0f}"


def table_airborne(sens: dict, turb: dict) -> None:
    print("Table airborne. Airborne array in the scenario runs (10 seeds × 120 s, ANC 5 dB unless noted).\n")
    print("| Case | Runs with usable bearings | Largest distance with a usable bearing | SNR_eff at 0–200 m (median) |")
    print("|---|---|---|---|")
    cases = (("111 dB", sens, "base_111"), ("120 dB", sens, "base_120"), ("130 dB", sens, "base_130"),
             ("130 dB, ANC 0 dB", sens, "130_anc0"), ("130 dB, ANC 15 dB", sens, "130_anc15"),
             ("130 dB, τ_int = 1 s", sens, "130_tau1"), ("130 dB, τ_int = 2 s", sens, "130_tau2"),
             ("130 dB, lift rotors stopped", sens, "130_stopped"),
             ("130 dB, rotors stopped, Cn2 = 1e-7", turb, "130_stopped_cn2e-7"))
    for label, data, case in cases:
        s = next(x for x in data["summary"] if x["case"] == case)
        d = s["use_maxdist"]
        dist = "—" if d != d else f"{d:.0f} m"
        print(f"| {label} | {s['seeds_used']} / {s['n_seeds']} | {dist} | {s['snr_bins']['0-200']:+.1f} dB |")
    print()


def table_gs_tt() -> None:
    rows = load("gs_tracker_main.json")
    snap = (med(r["snap_med"] for r in rows), med(r["snap_p90"] for r in rows))
    trk = (med(r["trk_med"] for r in rows), med(r["trk_p90"] for r in rows))
    nees = med(r["nees_mean"] for r in rows)
    print("Table gs_tt. Ground-station localisation error (111 dB, 10 seeds × 120 s, after 10 s).\n")
    print("| Model | Snapshot fix (m) | Tracker (m) | NEES mean |")
    print("|---|---|---|---|")
    print("| No travel time in the simulation | (earlier code version, not reproducible) | | |")
    print("| Travel time; tracker without the retarded-time model | (earlier code version, not reproducible) | | |")
    print(f"| Travel time; retarded-time tracker (main result) | {mp(snap)} | {mp(trk)} | {nees:.1f} |\n")


def table_gs_sens(sens: dict, turb: dict) -> None:
    print("Table gs_sens. Sensitivity of the ground-station tracker (median / p90 of the horizontal error, m).\n")
    print("| Factor | Value | Tracker (m) | Failures |")
    print("|---|---|---|---|")
    main = gs_runs("gs_tracker_main.json")
    print(f"| Main case | 111 dB, floor 0.5°, 5 m mast, 2 km, 39–42 m/s | {mp(main)} | {main[2]} |")
    v = [sens_case(sens, c) for c in ("base_120", "base_130")]
    print(f"| Source level | 120 dB / 130 dB | {' / '.join(mp(x) for x in v)} | {' / '.join(str(x[2]) for x in v)} |")
    v = [gs_runs("gs_floor_1deg.json"), sens_case(sens, "111_gsfloor2"), gs_runs("gs_floor_5deg.json")]
    print(f"| Bearing floor | 1° / 2° / 5° | {' / '.join(mp(x) for x in v)} | {' / '.join(str(x[2]) for x in v)} |")
    v = [gs_runs(f"gs_spacing_{s}.json") for s in SPACINGS]
    print(f"| Station spacing | {' / '.join(f'{s / 1000:g}' for s in SPACINGS)} km | "
          f"{' / '.join(mp(x) for x in v)} | {' / '.join(str(x[2]) for x in v)} |")
    v = gs_runs("gs_mast_10m.json")
    print(f"| Mast height | 10 m | {mp(v)} | {v[2]} |")
    v = (gs_runs("gs_target_speed_50.json") if (R / "gs_target_speed_50.json").exists()
         else gs_runs_from_out("gs_target_speed_50.out"))
    print(f"| Target speed | 50 m/s | {mp(v)} | {v[2]} |")
    print("| Wind shadow | off / on | (earlier code version, not reproducible) | |")
    v = sens_case(turb, "111_cn2e-7")
    print(f"| Turbulence | Cn2 = 1e-7 | {mp(v)} | {v[2]} |\n")


def table_height() -> None:
    d = load("gs_height_111dB.json")["summary"]
    both = load("gs_height_111dB_both.json")["summary"]
    print("Table height. Height error |h_hat - h| over all cycles after a 10 s warm-up.\n")
    print("| Error model | Single cycle, median / p90 (m) | Filtered, median / p90 (m) | Filtered below 29 m |")
    print("|---|---|---|---|")
    for case, label in (("A", "Bound only, 0.5° floor as random noise"), ("B", "Bound + 0.5° levelling error"),
                        ("B1", "Bound + 1° levelling error"), ("B2", "Bound + 2° levelling error"),
                        ("C", "0.5° levelling + refraction, no wind correction"),
                        ("D", "0.5° levelling + refraction, station wind corrected")):
        s = d[case]
        print(f"| {label} | {s['snap_med']:.1f} / {s['snap_p90']:.1f} | {s['kf_med']:.1f} / {s['kf_p90']:.1f} "
              f"| {100 * s['frac_below_prior']:.0f}% |")
    s = both["D"]
    print(f"\nCase D with the true range to the emission-time position and the emission-time height as the "
          f"reference: filtered {s['kf_med']:.0f} m / {s['kf_p90']:.0f} m; filter std median "
          f"{d['D']['kf_std_med']:.1f} m.\n")


def main() -> None:
    sens = load("sensitivity_runs.json")
    turb = load("sensitivity_runs_turbulence.json")
    table_airborne(sens, turb)
    table_gs_tt()
    table_gs_sens(sens, turb)
    table_height()


if __name__ == "__main__":
    main()
