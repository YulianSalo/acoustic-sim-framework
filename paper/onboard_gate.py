"""Per-line SNR gate for the onboard bearing: Monte Carlo of the beamformer (paper Sec. 6, 12 dB gate).

Monte Carlo of estimate_doa_lines (pyramid array, Bartlett, N = 1) in the coloured noise of
NoiseSpectrumModel at 40 m/s, against the combined per-line SNR (10·lg Σ s_n, per microphone per
5 Hz bin, the quantity logged as snr_line_log). Lines: [3] Fig. 2b orders 4/6/8/12 at
347/520/694/1041 Hz with relative amplitudes 0.66/1.00/0.46/0.80 (power ∝ amplitude²).
Reports 3-D angular RMSE, outlier share (error > 10°) and azimuth RMSE vs the CRB (doa_crb).
The gate is the lowest combined SNR where outliers are ≤ 5 % and RMSE_az ≤ 1.5·CRB_az.

Output: table on stdout (reference copy: results/onboard_gate.out). Run time ≈ 30 s:
  python paper/onboard_gate.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401  (repository root on sys.path)

from acoustic_tracking.sensing.detection import doa_crb  # noqa: E402
from acoustic_tracking.sensing.mic_array import array_offsets  # noqa: E402
from acoustic_tracking.sensing.noise_spectrum import NoiseSpectrumModel  # noqa: E402
from acoustic_tracking.sensing.simulated_sensor import estimate_doa_lines  # noqa: E402

F = np.array([347.0, 520.0, 694.0, 1041.0])
REL = np.array([0.66, 1.00, 0.46, 0.80]) ** 2
OFF = array_offsets()
M = len(OFF)
TRIALS = 400


def main() -> None:
    nm = NoiseSpectrumModel()
    covs = [nm.covariance(f, 40.0, 5.0, OFF, 5.0) for f in F]
    sig2 = np.array([np.real(np.trace(q)) / M for q in covs])
    gam = [q / s for q, s in zip(covs, sig2)]
    print("combined per-line SNR (dB) | RMSE 3-D (deg) | outliers >10 deg | RMSE_az / CRB_az (deg)")
    for el_deg in (5.0, 20.0):
        el, az0 = math.radians(el_deg), math.radians(31.0)
        d = np.array([math.cos(el) * math.cos(az0), math.cos(el) * math.sin(az0), math.sin(el)])
        print(f"-- elevation {el_deg:.0f} deg")
        for snr_db in np.arange(-6.0, 19.0, 3.0):
            s = REL / REL.sum() * 10 ** (snr_db / 10)          # per-line SNR, Σ s_n = combined
            lines = [(f, si * sg) for f, si, sg in zip(F, s, sig2)]
            crb_az, _ = doa_crb(s, F, gam, OFF, az0, el, n_snap=1, sigma_min_deg=1e-9, sigma_max_deg=180.0)
            rng = np.random.default_rng(1)
            err, eaz = [], []
            for _ in range(TRIALS):
                out = estimate_doa_lines(1000 * d, np.zeros(3), lines,
                                         lambda f: covs[int(np.argmin(abs(F - f)))], 1, rng, offsets=OFF)
                err.append(math.degrees(math.acos(float(np.clip(out @ d, -1, 1)))))
                eaz.append(math.degrees(math.remainder(math.atan2(out[1], out[0]) - az0, 2 * math.pi)))
            err, eaz = np.array(err), np.array(eaz)
            print(f"{snr_db:6.0f} | {math.sqrt(np.mean(err ** 2)):6.1f} | {100 * np.mean(err > 10):5.1f} % | "
                  f"{math.sqrt(np.mean(eaz ** 2)):6.1f} / {math.degrees(crb_az):5.1f}")


if __name__ == "__main__":
    main()
