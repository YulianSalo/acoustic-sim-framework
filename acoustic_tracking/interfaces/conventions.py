"""Frames, units and angle conventions.

- Frame ``ENU``: x east, y north, z up, metres; flat-earth scaling about the
  area centre (``environment/terrain.py``, ``CENTER_LAT``, ``CENTER_LON``, ``xy_to_latlon``).
- z = altitude above MSL (SRTM datum); AGL is derived as z - terrain height.
- Azimuth az = atan2(dy, dx): from +x (east) toward +y (north), CCW seen from
  above. Elevation el = asin(dz / r), positive up, in [-π/2, π/2].
  Unit vector d̂ = [cos el · cos az, cos el · sin az, sin el].
  The microphone arrays are not rotated (body axes aligned with ENU).
- Azimuths lie in [-π, π] (atan2 range); the canonical wrapped range is [-π, π)
  via ``wrap_to_pi``. Compare azimuths only through wrapped differences
  ``wrap_to_pi(a - b)``.
- SI units throughout; radians internally, degrees only at configuration and
  presentation boundaries.
- Levels: dB re 1e-12 W/m² (intensity level; "SPL" values use the same scale).
  SNR dB = 10·log10 of a power ratio.
- Sound speed is not defined here: it comes from the atmosphere model.
- Missing measurement sentinel: NaN.
"""
from __future__ import annotations

import numpy as np


def wrap_to_pi(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) to [-π, π) (rad): (a + π) mod 2π - π.

    May return +π for inputs within 1 ulp below an odd multiple of -π.
    """
    return (angle + np.pi) % (2 * np.pi) - np.pi
