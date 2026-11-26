"""Platform-noise calibration check (paper Table noise and its notes).

Checks the three calibrated airborne noise terms of ``sensing/noise_spectrum.NoiseSpectrumModel``
(totals from ``sensing/mic_array.py``) against the models or data they cite:

1. Wing trailing-edge noise: model total 62 dB at 20 m/s, log-normal at the BPM peak.
   Check: BPM TBL-TE 1/3-octave spectrum (Brooks, Pope & Marcolini 1989, NASA RP-1218,
   zero angle of attack, tripped and untripped), chord 0.15 m, span 0.8 m, observer at 90 deg
   (D_h = 1) at r = 0.3 / 0.5 / 1.0 m. BPM is a far-field model; r/c = 2-7 is marginal.
2. Microphone flow noise: model total 55 dB at 20 m/s, 40 log v, Goody shape at x = 0.3 m.
   Check: Goody (2004) absolute level, Phi(w) = tau_w^2 * delta / U * G(w delta / U), one-sided
   in w (assumed; +/-3 dB if not), for a flush point sensor (MEMS port << convective wavelength
   below ~2 kHz).
3. Rotor noise: model pre-ANC total 75 dB/rotor + 6 dB (4 rotors) at 45 m/s tip speed,
   residue log-normal at 1 kHz, 0.5 decade. Check: Intaratep et al. 2016 (AIAA 2016-2873),
   DJI Phantom II, 239 mm rotors, tip speed ~48 m/s at 3840 rpm, 4 rotors ~70 dBA at 1.51 m
   (take-off thrust); broadband hump 600-6000 Hz ~10 dB above the level below 600 Hz.
   Sensitivity of the airborne gate range to the residue peak (0.5 / 1 / 2 kHz) and width.

Output: report on stdout (reference copy: results/noise_calibration.out). Run time ≈ 1 min:
  python paper/noise_calibration.py
"""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (repository root on sys.path)

from acoustic_tracking.sensing.mic_array import WING_SPEED_EXP  # noqa: E402
from acoustic_tracking.sensing.noise_spectrum import NoiseSpectrumModel  # noqa: E402
from range_table import gate_range  # noqa: E402

RHO, C, NU = 1.225, 343.0, 1.5e-5
P_REF = 20e-6
F_LINE = 520.0                       # engine-line frequency for the PSD comparison
THIRD = 2 ** (1 / 6) - 2 ** (-1 / 6)  # 1/3-octave bandwidth / centre frequency


def db(x):
    return 10.0 * np.log10(np.maximum(x, 1e-300))


# ── 1. BPM TBL-TE, zero angle of attack ─────────────────────────────────────

def bpm_dstar(chord, re_c, tripped):
    lg = math.log10(re_c)
    if tripped:
        r = 0.0601 * re_c ** -0.114 if re_c <= 3e5 else 10 ** (3.411 - 1.5397 * lg + 0.1059 * lg ** 2)
    else:
        r = 10 ** (3.0187 - 1.5397 * lg + 0.1059 * lg ** 2)
    return r * chord


def _a_min(a):
    a = abs(a)
    if a < 0.204:
        return math.sqrt(67.552 - 886.788 * a * a) - 8.219
    if a <= 0.244:
        return -32.665 * a + 3.981
    return -142.795 * a ** 3 + 103.656 * a ** 2 - 57.757 * a + 6.006


def _a_max(a):
    a = abs(a)
    if a < 0.13:
        return math.sqrt(67.552 - 886.788 * a * a) - 8.219
    if a <= 0.321:
        return -15.901 * a + 1.098
    return -4.669 * a ** 3 + 3.491 * a ** 2 - 16.699 * a + 1.149


def bpm_a(st_ratio, re):
    a = abs(math.log10(st_ratio))
    if re < 9.52e4:
        a0 = 0.57
    elif re <= 8.57e5:
        a0 = -9.57e-13 * (re - 8.57e5) ** 2 + 1.13
    else:
        a0 = 1.13
    ar = (-20.0 - _a_min(a0)) / (_a_max(a0) - _a_min(a0))
    return _a_min(a) + ar * (_a_max(a) - _a_min(a))


def bpm_k1(re_c):
    lg = math.log10(re_c)
    if re_c < 2.47e5:
        return -4.31 * lg + 156.3
    if re_c <= 8.0e5:
        return -9.0 * lg + 181.6
    return 128.5


def bpm_tbl_te(v, chord=0.15, span=0.8, r=0.5, d_h=1.0, tripped=True):
    """1/3-octave centre frequencies (Hz) and band SPL (dB) of TBL-TE noise, alpha = 0."""
    m = v / C
    re_c = v * chord / NU
    ds = bpm_dstar(chord, re_c, tripped)               # pressure = suction side at alpha = 0
    st1 = 0.02 * m ** -0.6
    k1 = bpm_k1(re_c)
    fc = 1000.0 * 2.0 ** (np.arange(-20, 14) / 3.0)     # ~10 Hz .. 20 kHz
    spl = []
    for f in fc:
        st = f * ds / v
        one = 10 * math.log10(ds * m ** 5 * span * d_h / r ** 2) + bpm_a(st / st1, re_c) + k1 - 3.0
        spl.append(10 * math.log10(2 * 10 ** (one / 10)))   # both sides
    return fc, np.array(spl)


def band_total(fc, spl, lo=20.0, hi=10_000.0):
    keep = (fc >= lo) & (fc <= hi)
    return db(np.sum(10 ** (spl[keep] / 10)))


def band_psd_at(fc, spl, f):
    """PSD (dB/Hz) at f from the 1/3-octave band levels (log interpolation)."""
    psd = spl - db(THIRD * fc)
    return float(np.interp(math.log10(f), np.log10(fc), psd))


class BpmWing:
    """NoiseSpectrumModel with the wing term replaced by the BPM TBL-TE PSD (duck-typed .psd)."""

    def __init__(self, base, r, tripped=True):
        self.base, self.r, self.tripped = base, r, tripped

    def psd(self, f, airspeed, wind_speed):
        out = dict(self.base.psd(f, airspeed, wind_speed))
        f = np.atleast_1d(np.asarray(f, float))
        if airspeed >= 1.0:
            fc, spl = bpm_tbl_te(airspeed, r=self.r, tripped=self.tripped)
            psd_db = spl - db(THIRD * fc)                    # dB re (20 uPa)^2 / Hz
            wing = 1e-12 * 10 ** (np.interp(np.log10(f), np.log10(fc), psd_db) / 10)
        else:
            wing = np.zeros_like(f)
        out["total"] = out["total"] - out["wing"] + wing
        out["wing"] = wing
        return out


# ── 2. Goody (2004) absolute wall-pressure spectrum ─────────────────────────

def goody_psd_hz(f, v, x):
    """One-sided wall-pressure PSD per Hz (Pa^2/Hz) at frequency f (Goody 2004, flat plate)."""
    re_x = v * x / NU
    delta = 0.37 * x * re_x ** -0.2
    cf = 0.0592 * re_x ** -0.2
    tau_w = 0.5 * RHO * v * v * cf
    u_tau = math.sqrt(tau_w / RHO)
    r_t = (delta / v) * u_tau ** 2 / NU
    w = 2 * np.pi * np.asarray(f, float) * delta / v
    g = 3.0 * w ** 2 / ((w ** 0.75 + 0.5) ** 3.7 + (1.1 * r_t ** -0.57 * w) ** 7)
    phi_w = g * tau_w ** 2 * delta / v                  # Pa^2 / (rad/s)
    return 2 * np.pi * phi_w                            # Pa^2 / Hz


def spl_from_p2(p2):
    return db(p2 / P_REF ** 2)


# ── report ───────────────────────────────────────────────────────────────────

def main():
    model = NoiseSpectrumModel()
    out = []
    p = out.append

    p(f"1. WING TRAILING-EDGE NOISE  (code: 62 dB at 20 m/s, +{WING_SPEED_EXP:g} lg(v/20))")
    p("   BPM TBL-TE, alpha 0, chord 0.15 m, span 0.8 m, theta 90 deg (D_h 1), band 20 Hz-10 kHz")
    p("   v m/s  trip    r m   BPM total  code total   BPM PSD@520  code PSD@520 (dB/Hz)")
    for v in (20.0, 40.0, 80.0):
        code_psd = db(model.psd(np.array([F_LINE]), v, 5.0)["wing"][0] / 1e-12)
        code_tot = db(model.totals(v, 5.0)["wing"] / 1e-12)
        for tripped in (True, False):
            for r in (0.3, 0.5, 1.0):
                fc, spl = bpm_tbl_te(v, r=r, tripped=tripped)
                p(f"   {v:5.0f}  {'trip ' if tripped else 'clean'}  {r:4.1f}   {band_total(fc, spl):7.1f}"
                  f"    {code_tot:7.1f}     {band_psd_at(fc, spl, F_LINE):8.1f}     {code_psd:8.1f}")
    fc, spl = bpm_tbl_te(20.0, r=0.5)
    p(f"   BPM peak band at 20 m/s: {fc[np.argmax(spl)]:.0f} Hz; at 80 m/s: "
      f"{fc[np.argmax(bpm_tbl_te(80.0, r=0.5)[1])]:.0f} Hz")
    s20 = band_total(*bpm_tbl_te(20.0, r=0.5))
    s80 = band_total(*bpm_tbl_te(80.0, r=0.5))
    p(f"   BPM speed exponent 20->80 m/s: {(s80 - s20) / math.log10(4):.1f} lg(v)  (code {WING_SPEED_EXP:g})")
    p("")

    p("1b. Airborne gate range (12 dB gate, tau 0.2 s), lift rotors stopped: code wing PSD vs BPM wing PSD")
    p("    (BPM tripped, chord 0.15 m, span 0.8 m, D_h 1; r = 0.3 m reproduces the code's 62 dB total at 20 m/s)")
    p("    wing model         L_W   20 m/s   40 m/s   60 m/s   80 m/s")
    stopped = replace(model, noise_cancellation_db=300.0)
    for lw in (111.0, 130.0):
        rows = [("code (log-normal)", stopped)] + [(f"BPM r = {r:.1f} m", BpmWing(stopped, r)) for r in (0.3, 0.5)]
        for name, m in rows:
            rr = [gate_range(m, v, lw, 0.2) for v in (20.0, 40.0, 60.0, 80.0)]
            p(f"    {name:17s} {lw:5.0f}  " + "".join(f"{x:7.0f} m" for x in rr))
    p("")

    p("2. MICROPHONE FLOW NOISE  (code: 55 dB at 20 m/s before windscreen, +40 lg(v/20))")
    p("   Goody 2004 absolute, flush point sensor at x = 0.3 m")
    p("   v m/s  Goody total  code total(no screen)   Goody PSD@520  code PSD@520 (dB/Hz, 6 dB screen)")
    fgrid = np.geomspace(20.0, 10_000.0, 4000)
    for v in (20.0, 40.0, 80.0):
        psd = goody_psd_hz(fgrid, v, 0.3)
        tot = spl_from_p2(np.trapezoid(psd, fgrid))
        g520 = spl_from_p2(goody_psd_hz(F_LINE, v, 0.3))
        code_tot = db(model.totals(v, 5.0)["flow"] / 1e-12) + model.windscreen_reduction_db
        code_psd = db(model.psd(np.array([F_LINE]), v, 5.0)["flow"][0] / 1e-12)
        p(f"   {v:5.0f}   {tot:8.1f}       {code_tot:8.1f}             {g520:8.1f}       {code_psd:8.1f}")
    p("   (Goody = wall pressure under the boundary layer of the airframe skin. A microphone")
    p("    outside the boundary layer, e.g. on a strut in clean flow, sees far less; the code's")
    p("    55 dB then needs its own source.)")
    p("")

    p("3. ROTOR NOISE  (code: 75 dB/rotor + 10 lg 4 at 45 m/s tip speed, before ANC)")
    pre_anc = 75.0 + 10 * math.log10(4)
    hub = math.dist((0, 0, 0), (0.6, 0.6, 0.15))
    p(f"   code pre-ANC total at the array: {pre_anc:.1f} dB (unweighted); hub distance {hub:.2f} m")
    p(f"   Intaratep 2016: ~70 dBA at 1.51 m (4 rotors, 239 mm, ~48 m/s tip, take-off thrust)")
    p(f"     spherical scaling to {hub:.2f} m: ~{70 + 20 * math.log10(1.51 / hub):.0f} dBA "
      f"(A-weighting removes ~16 dB at the 128 Hz BPF, so the unweighted level is higher)")
    p("")
    p("   Airborne gate range (12 dB per-line gate, tau 0.2 s) vs rotor-residue spectrum, rotors on")
    p("   peak Hz  sigma dec   L_W   20 m/s   40 m/s   60 m/s   80 m/s")
    for lw in (111.0, 130.0):
        for peak, sig in ((1000.0, 0.5), (500.0, 0.5), (2000.0, 0.5), (2000.0, 0.3), (1000.0, 0.3)):
            m = replace(model, rotor_peak_hz=peak, rotor_sigma_dec=sig)
            rr = [gate_range(m, v, lw, 0.2) for v in (20.0, 40.0, 60.0, 80.0)]
            p(f"   {peak:7.0f}   {sig:6.2f}   {lw:5.0f}  " + "".join(f"{x:7.0f} m" for x in rr))
    m = model
    rot = m.psd(np.array([F_LINE]), 40.0, 5.0)["rotor"][0]
    for peak in (500.0, 2000.0):
        r2 = replace(m, rotor_peak_hz=peak).psd(np.array([F_LINE]), 40.0, 5.0)["rotor"][0]
        p(f"   residue PSD at {F_LINE:.0f} Hz, peak {peak:.0f} Hz vs 1 kHz: {db(r2 / rot):+.1f} dB")
    print("\n".join(out))


if __name__ == "__main__":
    main()
