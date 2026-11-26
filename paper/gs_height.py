"""Target height from ground-station elevation: feasibility study (paper Sec. 8.6, Table height).

No package change. For each seed, ``run_scenario`` gives the true source path, the stations
and the 2-D ``GroundStationTracker`` estimate. Then, once per GS cycle (1 s), each station
gets a simulated elevation measurement and a height estimate h_i = z_gs + r_hat * tan(el_hat),
with r_hat from the 2-D tracker (truth-free). Heights are fused per cycle (inverse variance)
and filtered over time (1-D Kalman, random-walk height).

Elevation model of the 3-mic horizontal triangle (same CRB as ``detection.doa_sigma_crb``):
the phase derivative is k*(p . du/del) = -k*sin(el)*(p . u_h), so
    sigma_el = sigma0 / sin(el),   sigma0 = unclamped per-line CRB from the per-line SNR.
A horizontal array measures the horizontal slowness p = cos(el)/c, so it knows |el| (the sign
is known: the source is above) and the ground-reflected image (el -> -el) has the same
horizontal phase pattern (no elevation bias from the reflection; level change only).

Error terms (cases):
  A  random CRB noise only; 0.5 deg floor drawn as random noise each cycle (as the azimuth model)
  B  A + per-station calibration (levelling) bias N(0, floor), fixed per run
  C  B + atmosphere: ray traced in the scenario's c_eff(z) = c(T(z)) + wind(z) . dir;
     the station converts slowness with c(T) at the station (thermometer, no wind correction)
  D  as C, but the station also corrects the wind at its own height (anemometer): only the
     sound-speed and wind *gradients* (refraction) remain
  B1/B2 = B with floor 1 / 2 deg
Wind vector: meteorological from-direction d -> blows toward d + 180 deg, ENU
(-sin d, -cos d) * w(h). (``AtmosphericProfile.effective_sound_speed`` mixes the
meteorological and math angle conventions; not used here.)
Station ambient: wind at the station height (5 m AGL), not at the follower altitude, so the
station SNR is a little higher than in ``run_scenario``.
Sound travel time: each station hears the source at its emission time t_e = t - r/c
(``propagation.emission_time``, c = c(T) at the path mid height as ``simulation.emission_state``;
true path = ``src_log`` interpolated, straight back-extrapolation before t = 0 as
``path_with_history``). Elevation, SNR and the ray trace use that emission-time state. The station
converts with the range to the retarded track position q = p - v*tau (p, cov from the 2-D tracker;
v = track difference over 2 s; tau from |q - station| and the assumed height, mid of the band;
fixed point), truth-free. sigma_r from the position covariance only (velocity error not included).
Error: against the CURRENT true height.

Diagnostics (``--diag``, not truth-free, for the error budget only): ``range`` uses the true
horizontal range to the emission-time position instead of the track; ``ref`` scores against the
emission-time height (mean over the contributing stations) instead of the current height;
``both`` = both (paper text: 12 m / 31 m for case D). Output then goes to
``results/gs_height_<L>dB_<diag>.json``.

Paper: Table height = cases A, B, B1, B2, C, D (single cycle = "snapshot", filtered = "Kalman").
Requires the SRTM tile terrain_data/N50E019.hgt. Run time ≈ 3–5 min per call:
  python paper/gs_height.py [--seeds 1-10] [--time 120] [--lw 111] [--diag none|range|ref|both]
Output: report on stdout; summary JSON results/gs_height_<L>dB[_<diag>].json.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (repository root on sys.path)

WARMUP_S = 10.0
PRIOR_LO, PRIOR_HI = 150.0, 250.0                    # m AGL (SimConfig source_agl_min/max)
PRIOR_STD = (PRIOR_HI - PRIOR_LO) / np.sqrt(12.0)     # 28.9 m, uniform band
Q_VZ = 2.0                                            # m/s, random-walk height process std
V_WIN_S = 2.0                                         # s, window of the track velocity difference
H_ASSUMED_AGL = 0.5 * (PRIOR_LO + PRIOR_HI)           # m, height used for tau (as the GS tracker)
CASES = ("A", "B", "C", "D", "B1", "B2")
FLOOR = {"A": 0.5, "B": 0.5, "C": 0.5, "D": 0.5, "B1": 1.0, "B2": 2.0}
DIST_BINS = (0, 250, 500, 750, 1000, 1500, 5000)


# ── atmosphere: stratified effective sound speed and ray tracing ──────────────

def c_eff_profile(atmo, z_asl, toward_xy):
    """c(T(z)) + wind(z) . u (m/s) along the horizontal unit vector *toward_xy* (propagation)."""
    d = atmo.wind_dir_rad                                     # meteorological, from-direction
    wdir = -np.array([np.sin(d), np.cos(d)])                  # blows toward d + 180 deg (ENU)
    h_agl = np.maximum(z_asl - atmo.ground_elev, 0.1)
    w = atmo.wind_speed_ref * (h_agl / atmo.wind_ref_h) ** atmo.wind_power
    c = np.sqrt(1.4 * 287.05 * (288.15 - atmo.temp_lapse_rate_K_per_m * z_asl))
    return c + w * float(wdir @ toward_xy)


def arrival_elevation(atmo, z0, z1, r_h, toward_xy, n=200):
    """Ray arrival elevation (rad) at the station (z0) for a source at height z1, range r_h.

    Stratified medium, effective-sound-speed approximation: Snell invariant
    p = cos(el(z)) / c_eff(z); x(z1) = integral cot(el) dz. Bisection on el0.
    Returns (el0, p) or (nan, nan) if no direct ray (turning point below the source).
    """
    zz = np.linspace(z0, z1, n)
    ce = c_eff_profile(atmo, zz, toward_xy)

    def x_of(el0):
        p = np.cos(el0) / ce[0]
        cos_e = p * ce
        if np.any(cos_e >= 1.0):
            return np.inf, p
        cot = cos_e / np.sqrt(1.0 - cos_e ** 2)
        return float(np.trapezoid(cot, zz)), p

    lo, hi = 1e-4, np.pi / 2 - 1e-6
    if x_of(lo)[0] < r_h:                     # even the flattest ray falls short (should not happen)
        return float("nan"), float("nan")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        x, _ = x_of(mid)
        if x > r_h:
            lo = mid
        else:
            hi = mid
    el0 = 0.5 * (lo + hi)
    return el0, np.cos(el0) / ce[0]


# ── one seed ─────────────────────────────────────────────────────────────────

def run_seed(args):
    seed, max_time, lw, diag = args
    from acoustic_tracking.environment.propagation import emission_time, terrain_intensity
    from acoustic_tracking.environment.terrain import load_terrain
    from acoustic_tracking.sensing.detection import doa_sigma_crb
    from acoustic_tracking.sensing.mic_array import GS_MIC_OFFSETS, screened_ambient_spl, spl_to_intensity
    from acoustic_tracking.sensing.noise_spectrum import line_snr_db, pink_psd
    from acoustic_tracking.sound_source.models.piston_fixed_wing import PistonEngineSignature
    from terrain_uav_poc.simulation import (SimConfig, lw_to_power, run_scenario,
                                            scenario_half_size, setup_scenario)

    cfg = SimConfig(playback_speed=0.0, owm_api_key="", max_time=max_time,
                    engine_signature=PistonEngineSignature(source_lw_db=lw))
    with contextlib.redirect_stdout(io.StringIO()):
        terrain = load_terrain(common.terrain_tile(), half_size_m=scenario_half_size(cfg))
        sc = setup_scenario(terrain, cfg, rng_seed=seed)
        r = run_scenario(terrain, cfg, sc)
    atmo = sc["atmo"]
    gs = np.asarray(sc["ground_stations"], float)
    t = np.asarray(r.times)
    src = np.asarray(r.src_log, float)
    trk = np.asarray(r.gs_track_pos_log, float)
    trk_cov = np.asarray(r.gs_track_cov_log, float)
    sig = cfg.engine_signature
    p_w = lw_to_power(lw)
    rng_i = np.random.default_rng(10_000 + seed)            # intensity draws (own stream)
    rng = np.random.default_rng(20_000 + seed)              # measurement noise
    cal = {c: rng.normal(0.0, np.radians(FLOOR[c]), len(gs)) for c in CASES}   # per-station bias

    # station ambient as station_doa_2d (windscreen on the wind part only), wind at 5 m AGL
    gs_amb = spl_to_intensity(screened_ambient_spl(atmo.wind_speed(5.0), cfg.gs_windscreen_db))
    idx = [i for i in range(0, len(t), 5) if t[i] >= 1.0]   # GS cycle: every 5th step (1 s)
    v0 = (src[1] - src[0]) / (t[1] - t[0])

    def src_at(te):                                      # true path, back-extrapolated before t[0]
        if te <= t[0]:
            return src[0] + v0 * (te - t[0])
        return np.array([np.interp(te, t, src[:, j]) for j in range(3)])

    n_win = int(round(V_WIN_S / cfg.dt))

    rows = []                                                # per cycle
    kf = {c: None for c in CASES}                            # (z, P, t)
    for i in idx:
        z_true = src[i][2]                                   # error against the current height
        dmin = float(np.min(np.linalg.norm(gs[:, :2] - src[i][:2], axis=1)))
        have_trk = np.all(np.isfinite(trk[i]))
        v_trk = None
        if have_trk and i >= n_win and np.all(np.isfinite(trk[i - n_win])):
            v_trk = (trk[i] - trk[i - n_win]) / (t[i] - t[i - n_win])
        per_case = {c: [] for c in CASES}
        z_emit = []
        st_rows = []
        for k, g in enumerate(gs):
            c_path = float(atmo.sound_speed(0.5 * (src[i][2] + g[2])))
            t_e = emission_time(src_at, float(t[i]), g, c_path)
            s = src_at(t_e)                                  # emission-time source state
            vel = (s - src_at(t_e - cfg.dt)) / cfg.dt
            lines = sig.spectral_lines(float(np.linalg.norm(vel)))
            d_xy = s[:2] - g[:2]
            r_h = float(np.linalg.norm(d_xy))
            if r_h < 10.0:
                continue
            el_true = float(np.arctan2(s[2] - g[2], r_h))
            _, rx = terrain_intensity(terrain, s, g, atmo=atmo, rng=rng_i, source_vel=vel,
                                      source_strength=cfg.source_strength, spectral_lines=lines,
                                      source_power_w=p_w, return_lines=True)
            pl = line_snr_db(rx, lambda f: pink_psd(f, gs_amb), 5.0)
            s0 = doa_sigma_crb(pl["snr_lin"], pl["f"], GS_MIC_OFFSETS, sigma_min_deg=1e-6)
            if s0 >= np.radians(44.0):
                continue                                     # no information
            sig_rand = min(s0 / max(np.sin(el_true), 1e-3), np.radians(45.0))
            # atmosphere (ray traced): arrival elevation and the station's straight-line reading
            toward = -d_xy / r_h                             # propagation: source -> station
            el0, p = arrival_elevation(atmo, g[2], s[2], r_h, toward)
            c_st_T = np.sqrt(1.4 * 287.05 * (288.15 - atmo.temp_lapse_rate_K_per_m * g[2]))
            c_st_eff = c_eff_profile(atmo, np.array([g[2]]), toward)[0]
            el_C = float(np.arccos(np.clip(c_st_T * p, -1, 1))) if np.isfinite(p) else np.nan
            el_D = float(np.arccos(np.clip(c_st_eff * p, -1, 1))) if np.isfinite(p) else np.nan
            if not have_trk or v_trk is None:
                continue
            # range to the retarded 2-D track position q = p - v*tau, std along the line
            z_ass = g[2] - 5.0 + H_ASSUMED_AGL               # station ground + mid of the band
            tau = 0.0
            for _ in range(20):
                q = trk[i] - v_trk * tau
                tau_new = float(np.hypot(np.linalg.norm(q - g[:2]), z_ass - g[2])) / c_path
                if abs(tau_new - tau) < 1e-4:
                    break
                tau = tau_new
            dv = trk[i] - v_trk * tau - g[:2]
            r_hat = float(np.linalg.norm(dv))
            if diag in ("range", "both"):
                r_hat = r_h                                  # diagnostic: true emission range
            z_emit.append(s[2])
            if r_hat < 10.0:
                continue
            u = dv / r_hat
            sig_r = float(np.sqrt(max(u @ trk_cov[i] @ u, 0.0)))
            st_rows.append(dict(k=k, el=el_true, r_h=r_h, sig_rand=sig_rand,
                                bias_C=el_C - el_true, bias_D=el_D - el_true))
            for c in CASES:
                fl = np.radians(FLOOR[c])
                if c == "A":
                    e_sys, s_meas = 0.0, max(sig_rand, fl)
                else:
                    e_sys = cal[c][k]
                    if c == "C":
                        e_sys += el_C - el_true
                    elif c == "D":
                        e_sys += el_D - el_true
                    s_meas = sig_rand
                el_hat = el_true + e_sys + rng.normal(0.0, s_meas)
                el_hat = float(np.clip(el_hat, 1e-3, np.pi / 2 - 1e-3))
                h = g[2] + r_hat * np.tan(el_hat)
                s_el = np.hypot(sig_rand, fl)                # what the station assumes
                var = (np.tan(el_hat) * sig_r) ** 2 + (r_hat / np.cos(el_hat) ** 2 * s_el) ** 2
                per_case[c].append((h, var))
        if diag in ("ref", "both") and z_emit:
            z_true = float(np.mean(z_emit))                  # diagnostic: emission-time height
        row = dict(t=float(t[i]), z=float(z_true), dmin=dmin, n_st=len(st_rows), st=st_rows)
        for c in CASES:
            if per_case[c]:
                hv = np.array(per_case[c])
                w = 1.0 / hv[:, 1]
                z_f = float(np.sum(w * hv[:, 0]) / np.sum(w))
                v_f = float(1.0 / np.sum(w))
                row[f"snap_{c}"] = z_f - z_true
                # 1-D Kalman, random-walk height
                if kf[c] is None:
                    kf[c] = (z_f, v_f, t[i])
                else:
                    z, P, t0 = kf[c]
                    P = P + Q_VZ ** 2 * (t[i] - t0)
                    K = P / (P + v_f)
                    kf[c] = (z + K * (z_f - z), (1 - K) * P, t[i])
                row[f"kf_{c}"] = kf[c][0] - z_true
                row[f"kfstd_{c}"] = float(np.sqrt(kf[c][1]))
            else:
                row[f"snap_{c}"] = np.nan
                row[f"kf_{c}"] = (kf[c][0] - z_true) if kf[c] is not None else np.nan
                row[f"kfstd_{c}"] = np.nan
        rows.append(row)
    z = src[:, 2]
    return dict(seed=seed, src_agl=float(sc["source_agl"]), z_range=float(z.max() - z.min()),
                rows=rows)


# ── report ───────────────────────────────────────────────────────────────────

def pct(a, q):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else float("nan")


def report(res):
    out = []
    p = out.append
    late = [r for s in res for r in s["rows"] if r["t"] >= WARMUP_S]
    p(f"seeds: {[s['seed'] for s in res]}; cycles after {WARMUP_S:.0f} s: {len(late)}")
    p(f"prior: {PRIOR_LO:.0f}-{PRIOR_HI:.0f} m AGL, std {PRIOR_STD:.1f} m (go/no-go reference)")
    p("true source height span per seed (m): "
      + ", ".join(f"{s['seed']}:{s['z_range']:.0f}" for s in res))
    p("")
    # per-station measurement statistics
    st = [x for r in late for x in r["st"]]
    el = np.degrees([x["el"] for x in st])
    sr = np.degrees([x["sig_rand"] for x in st])
    bC = np.degrees([x["bias_C"] for x in st])
    bD = np.degrees([x["bias_D"] for x in st])
    p("station measurements (all stations, all cycles)")
    p(f"  elevation (deg)          median {pct(el, 50):5.1f}  p10 {pct(el, 10):5.1f}  p90 {pct(el, 90):5.1f}")
    p(f"  random sigma_el (deg)    median {pct(sr, 50):5.2f}  p90 {pct(sr, 90):5.2f}")
    p(f"  atmos. bias C (deg)      median {pct(bC, 50):+5.2f}  p10 {pct(bC, 10):+5.2f}  p90 {pct(bC, 90):+5.2f}")
    p(f"  atmos. bias D (deg)      median {pct(bD, 50):+5.2f}  p10 {pct(bD, 10):+5.2f}  p90 {pct(bD, 90):+5.2f}")
    for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 90)):
        m = (el >= lo) & (el < hi)
        if m.any():
            p(f"    el {lo:2d}-{hi:2d} deg: n {m.sum():5d}  sigma_rand med {np.median(sr[m]):5.2f}"
              f"  bias C med {np.median(bC[m]):+5.2f}  bias D med {np.median(bD[m]):+5.2f}")
    p("")
    p("height error (m), all seeds after warm-up: |error| median / p90; filtered std median")
    p("case  snapshot(fused)      filtered (Kalman)    kf std   frac |err|<PRIOR_STD")
    summary = {}
    for c in CASES:
        sn = np.abs([r[f"snap_{c}"] for r in late])
        kf = np.abs([r[f"kf_{c}"] for r in late])
        ks = [r[f"kfstd_{c}"] for r in late]
        frac = float(np.mean(kf[np.isfinite(kf)] < PRIOR_STD)) if np.isfinite(kf).any() else float("nan")
        summary[c] = dict(snap_med=pct(sn, 50), snap_p90=pct(sn, 90), kf_med=pct(kf, 50),
                          kf_p90=pct(kf, 90), kf_std_med=pct(ks, 50), frac_below_prior=frac)
        p(f"  {c:3s}  {pct(sn, 50):6.1f} / {pct(sn, 90):6.1f}     {pct(kf, 50):6.1f} / {pct(kf, 90):6.1f}"
          f"      {pct(ks, 50):6.1f}   {frac:5.2f}")
    p("")
    p("filtered |error| median (m) vs distance to the nearest station (m)")
    hdr = "  case " + "".join(f"{lo:>5d}-{hi:<5d}" for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]))
    p(hdr)
    for c in CASES:
        cells = []
        for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
            v = [abs(r[f"snap_{c}"]) for r in late if lo <= r["dmin"] < hi]
            cells.append(f"{pct(v, 50):10.1f} ")
        p(f"  {c:4s} " + "".join(cells))
    n_bin = [sum(1 for r in late if lo <= r["dmin"] < hi) for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:])]
    p("  n    " + "".join(f"{n:10d} " for n in n_bin))
    p("  (this table: snapshot fused error, not filtered)")
    p("")
    p("per seed, filtered |error| median (m): case A / B / C / D")
    for s in res:
        lr = [r for r in s["rows"] if r["t"] >= WARMUP_S]
        cells = [pct(np.abs([r[f"kf_{c}"] for r in lr]), 50) for c in ("A", "B", "C", "D")]
        p(f"  seed {s['seed']:2d}  AGL {s['src_agl']:5.0f} m   " + " / ".join(f"{v:6.1f}" for v in cells))
    return "\n".join(out), summary


def parse_seeds(text):
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in text.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--time", type=float, default=120.0)
    ap.add_argument("--lw", type=float, default=111.0)
    ap.add_argument("--diag", default="none", choices=("none", "range", "ref", "both"))
    a = ap.parse_args()
    seeds = parse_seeds(a.seeds)
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run_seed, [(s, a.time, a.lw, a.diag) for s in seeds]))
    text, summary = report(res)
    print(text)
    sfx = "" if a.diag == "none" else f"_{a.diag}"
    out = common.results_path(f"gs_height_{int(a.lw)}dB{sfx}.json")
    out.write_text(json.dumps(dict(args=vars(a), summary=summary), indent=2))


if __name__ == "__main__":
    main()
