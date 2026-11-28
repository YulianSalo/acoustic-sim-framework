"""Engine acoustic signatures for fixed-wing UAVs with a piston engine (calibration source: Zaritskyi & Ponomarenko 2025, [3]).

Models (dataclasses; ``spectral_lines(source_speed)`` -> list of (freq_Hz, weight), sum 1):
- ``EngineSignature``: generic single-cylinder 2-stroke (small recon UAV): f0 80-100 Hz
  over 30-120 m/s, 5 harmonics, resonance weight 0.50.
- ``PistonEngineSignature(EngineSignature)``: 4-cylinder 2-stroke (MD 550) of Zaritskyi &
  Ponomarenko, IJC 24(2) 2025, pp. 387-396 ([3]). Shaft-order lines f_m = m * n / 60
  (n = shaft rpm; firing f0 = N_cyl * n / 60 = 333.3-433.3 Hz for 5000-6500 rpm over
  35-42 m/s), m in ``PFW_SHAFT_ORDERS``, intensity weights = amplitude² of the lines
  digitised from [3] Fig. 2b. No resonance
  cluster ([3] shows none). ``cylinder_tones(n_rpm)`` returns [3] eq. 1 lines directly.

Spectrum (``EngineSignature``): f0 is linear in airspeed between (v_min, f0_min) and
(v_max, f0_max), clipped to that range. Harmonics n * f0 carry weight 1/sqrt(n). A Gaussian
structural resonance (centre 650-700 Hz, sigma ``f_res_sigma``, ``n_res_lines`` lines over
+-2 sigma) adds ``res_weight`` times the harmonic weight sum. All weights are then normalised
to sum 1. ``PistonEngineSignature`` uses the same f0(airspeed) and overrides the lines.
``doppler_shifted_lines`` scales each frequency by a given Doppler ratio, weights kept.

Randomness: the resonance centre defaults to 675 Hz (mid-range). ``randomise_resonance(rng)``
draws it from the injected shared rng (one uniform in [650, 700]; unit-to-unit variation).
``simulation.setup_scenario`` calls it once per scenario, before the trajectory
draws; that order is part of the shared-rng draw sequence. For
``PistonEngineSignature`` the centre (and ``f_res_sigma``, ``n_harmonics``, ``res_weight``,
``n_res_lines``) is unused; the draw is kept so the scenario geometry per seed stays the
same as in the published results.

Notes:
- ``doppler_shifted_lines`` is not used by the simulation (``terrain_intensity`` applies the
  Doppler shift).
- f0 is clipped to [f0_min, f0_max] outside [v_min, v_max].
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


# ── Default engine parameters (small single-cylinder 2-stroke) ──

F0_MIN:   float = 80.0    # Hz — fundamental at minimum cruise speed
F0_MAX:   float = 100.0   # Hz — fundamental at maximum cruise speed
V_MIN:    float = 30.0    # m/s — minimum airspeed for the RPM model
V_MAX:    float = 120.0   # m/s — maximum airspeed

F_RES_MIN: float = 650.0  # Hz — structural resonance lower bound
F_RES_MAX: float = 700.0  # Hz — structural resonance upper bound
F_RES_SIGMA: float = 8.0  # Hz — Gaussian half-width of resonance peak

N_HARMONICS: int  = 5     # number of harmonics (1 = fundamental only)
RES_WEIGHT:  float = 0.50  # weight of resonance peak relative to fundamental

# ── Class-2 piston-engine UAV parameters (Zaritskyi et al. 2025) ─
# 4-cylinder 2-stroke (MD 550), 5000–6500 rpm cruise → 333–433 Hz firing fundamental
# Zaritskyi Table 3: f_cyl(k) = k·n_rpm/(30·s_strokes), s_strokes=2

PFW_RPM_MIN:  float = 5000.0   # rpm — lower cruise RPM
PFW_RPM_MAX:  float = 6500.0   # rpm — upper cruise RPM
PFW_N_CYL:   int   = 4        # number of cylinders
PFW_S_STROKE: int   = 2        # 2-stroke
PFW_V_MIN:   float = 35.0     # m/s (~125 km/h low cruise)
PFW_V_MAX:   float = 42.0     # m/s (~150 km/h max cruise)
PFW_N_HARMONICS: int = 4      # k = 1,2,3,4 per paper Table 3 (unused by the shaft-order lines)
# Shaft-order lines from [3] Fig. 2b (recording on the flight path, n ≈ 5185 rpm: comb
# spacing 86.4 Hz, least squares). Digitised from the page render (axes calibrated on the tick
# marks: ±3 Hz, ±12 units of 8000); y axis = linear |FFT| magnitude of the ±1 waveform
# (Fig. 1a), so the amplitudes are pressure amplitudes and the intensity weight is amp².
# Kept: orders within -12 dB of the strongest (order 6); the next lines are at -13.5 dB
# (m = 5, 19). A 145 Hz line (order 1.67, not a shaft order) is left out.
PFW_SHAFT_ORDERS: Tuple[int, ...] = (4, 6, 7, 8, 9, 10, 11, 12, 13, 15, 18)
PFW_SHAFT_ORDER_AMPS: Tuple[float, ...] = (5395.0, 8316.0, 3992.0, 3622.0, 2947.0, 6154.0,
                                          3580.0, 6555.0, 2705.0, 5785.0, 3622.0)
# Sound power level of the 2-stroke ICE (dB re 1 pW): lower bound from the reported
# >10 km audibility in calm weather (Zaritskyi & Ponomarenko 2025) with 6 dB per
# distance doubling and a 20 dB SPL threshold.
PFW_LW_DB:   float = 111.0


# ── Spectral line builder ─────────────────────────────────────

@dataclass
class EngineSignature:
    """Fixed-wing UAV engine acoustic signature.

    Parameters
    ----------
    f0_min, f0_max : float
        Fundamental frequency range (Hz) over the airspeed envelope.
    v_min, v_max : float
        Airspeed range (m/s) corresponding to f0_min/f0_max.
    f_res_center : float
        Center of the structural resonance peak (Hz).
        If None, sampled uniformly from [F_RES_MIN, F_RES_MAX] at init.
    f_res_sigma : float
        Gaussian standard deviation of the resonance peak (Hz).
    n_harmonics : int
        Number of harmonics to include (1 = fundamental only).
    res_weight : float
        Relative acoustic power of the resonance peak vs. fundamental.
    n_res_lines : int
        Number of discrete lines used to approximate the resonance Gaussian.
    source_lw_db : float or None
        Sound power level L_W (dB re 1 pW) of the engine. None = not specified:
        the simulation then uses the monopole strength ``SimConfig.source_strength``.
    """
    f0_min:       float = F0_MIN
    f0_max:       float = F0_MAX
    v_min:        float = V_MIN
    v_max:        float = V_MAX
    f_res_center: float | None = None   # set in __post_init__
    f_res_sigma:  float = F_RES_SIGMA
    n_harmonics:  int   = N_HARMONICS
    res_weight:   float = RES_WEIGHT
    n_res_lines:  int   = 7             # discrete approx of Gaussian resonance
    source_lw_db: float | None = None   # engine sound power level (dB re 1 pW); None = unspecified

    def __post_init__(self):
        if self.f_res_center is None:
            # Fix at mid-range (deterministic unless caller overrides)
            self.f_res_center = 0.5 * (F_RES_MIN + F_RES_MAX)

    # ── Core API ──────────────────────────────────────────────

    def fundamental(self, source_speed: float) -> float:
        """Current fundamental frequency given airspeed (m/s)."""
        t = np.clip((source_speed - self.v_min) / max(self.v_max - self.v_min, 1e-6),
                    0.0, 1.0)
        return self.f0_min + (self.f0_max - self.f0_min) * t

    def spectral_lines(self, source_speed: float) -> List[Tuple[float, float]]:
        """Return list of (frequency_Hz, relative_weight) for the emitted spectrum.

        The list covers:
          1. Fundamental + N_HARMONICS–1 overtones with 1/√n amplitude envelope.
          2. A Gaussian structural resonance cluster discretised into n_res_lines.

        All weights are normalised so they sum to 1.0.
        """
        f0 = self.fundamental(source_speed)
        lines: List[Tuple[float, float]] = []

        # Harmonic series: amplitude ∝ 1/√n  (energy ∝ 1/n)
        for n in range(1, self.n_harmonics + 1):
            freq   = n * f0
            weight = 1.0 / np.sqrt(n)
            lines.append((freq, weight))

        # Structural resonance: Gaussian cluster
        res_freqs = np.linspace(self.f_res_center - 2 * self.f_res_sigma,
                                self.f_res_center + 2 * self.f_res_sigma,
                                self.n_res_lines)
        raw_weights = np.exp(-0.5 * ((res_freqs - self.f_res_center)
                                     / self.f_res_sigma) ** 2)
        # Scale so integrated resonance cluster equals res_weight × (sum of harmonics)
        harmonic_total = sum(w for _, w in lines)
        res_scale      = self.res_weight * harmonic_total / raw_weights.sum()
        for f, w in zip(res_freqs, raw_weights):
            lines.append((float(f), float(w * res_scale)))

        # Normalise to unit sum
        total = sum(w for _, w in lines)
        return [(f, w / total) for f, w in lines]

    def doppler_shifted_lines(
        self,
        source_speed: float,
        doppler_ratio: float,
    ) -> List[Tuple[float, float]]:
        """Spectral lines as observed after Doppler shift.

        Each emitted frequency f_src is received as f_obs = f_src * doppler_ratio.
        Weights are unchanged (intensity scaling is handled in terrain_intensity).
        """
        return [(f * doppler_ratio, w)
                for f, w in self.spectral_lines(source_speed)]

    def randomise_resonance(self, rng: np.random.Generator) -> None:
        """Draw a new resonance centre from [F_RES_MIN, F_RES_MAX].

        Call once per scenario so every simulation has a slightly different
        signature (simulating unit-to-unit manufacturing variation).
        """
        self.f_res_center = float(rng.uniform(F_RES_MIN, F_RES_MAX))


# ── Class-2 piston-engine calibrated signature ────────────────

@dataclass
class PistonEngineSignature(EngineSignature):
    """Spectral signature of the Class-2 piston-engine UAV (MD 550, 4-cyl 2-stroke, 37 kW; [3]).

    Lines: shaft orders f_m = m·n/60, n = 60·f₀/N_cyl from the airspeed (f₀ = firing
    frequency, 333–433 Hz for 5000–6500 rpm over 35–42 m/s, clipped). Intensity weights:
    amp² of the [3] Fig. 2b lines (``PFW_SHAFT_ORDERS`` / ``PFW_SHAFT_ORDER_AMPS``),
    normalised to sum 1; the same weights at every rpm (one recording). No resonance cluster.

    Inherited resonance / harmonic fields are not used by ``spectral_lines``.
    """
    f0_min:      float = PFW_RPM_MIN / (30 * PFW_S_STROKE) * PFW_N_CYL
    f0_max:      float = PFW_RPM_MAX / (30 * PFW_S_STROKE) * PFW_N_CYL
    v_min:       float = PFW_V_MIN
    v_max:       float = PFW_V_MAX
    n_harmonics: int   = PFW_N_HARMONICS
    res_weight:  float = 0.30   # resonance is proportionally smaller vs strong harmonics
    source_lw_db: float | None = PFW_LW_DB   # 2-stroke ICE sound power level (dB re 1 pW)

    def spectral_lines(self, source_speed: float) -> List[Tuple[float, float]]:
        """Shaft-order lines (frequency_Hz, intensity weight), weights sum to 1."""
        f_shaft = self.fundamental(source_speed) / PFW_N_CYL
        w = np.asarray(PFW_SHAFT_ORDER_AMPS) ** 2
        w = w / w.sum()
        return [(float(m * f_shaft), float(wm)) for m, wm in zip(PFW_SHAFT_ORDERS, w)]

    @staticmethod
    def cylinder_tones(n_rpm: float,
                       n_cyl: int = PFW_N_CYL,
                       s_strokes: int = PFW_S_STROKE,
                       k_max: int = 4) -> List[Tuple[float, float]]:
        """Compute cylinder/engine tones directly from RPM (eq. 1 in paper).

        Returns list of (freq_Hz, weight) for harmonics k=1..k_max.
        Useful for validating against paper Table 3.
        """
        f_cyl1 = n_rpm / (30.0 * s_strokes)   # fundamental cylinder tone
        lines = []
        for k in range(1, k_max + 1):
            freq = k * f_cyl1 * n_cyl
            weight = 1.0 / np.sqrt(k)          # 1/√k amplitude envelope
            lines.append((float(freq), float(weight)))
        total = sum(w for _, w in lines)
        return [(f, w / total) for f, w in lines]
