"""Optional live-weather adapter (OpenWeatherMap), fail-soft.

``WeatherFetcher.get()`` returns a dict of atmosphere parameters. ``apply_to_profile(atmo)``
writes them into an ``AtmosphericProfile`` in place: wind speed and direction, humidity,
Cn2, temperature lapse rate and inversion height. ``WeatherFetcher(api_key, lat, lon,
refresh_interval, verbose)``: an empty or None key never touches the network.

Endpoint (stdlib ``urllib`` only, ``TIMEOUT`` s):
    GET https://api.openweathermap.org/data/2.5/weather
        ?lat={lat}&lon={lon}&units=metric&appid={key}

Returned keys: wind_speed_ref (m/s at 10 m), wind_dir_deg (meteorological), humidity_sl
(% RH), turbulence_Cn2 (m^-2/3), temperature_c (°C, informational), temp_lapse_rate_K_per_m,
inversion_height_m (m AGL), source ("live" or "default"), fetched_at (``time.time()``).

Stability: OWM has no Cn2. A Pasquill-Gifford class A-F (Slade 1968) is estimated from
wind speed, cloud cover and the UTC hour, then mapped to Cn2, lapse rate and inversion
height by fixed tables (a coarse heuristic).

Fail-soft: without a key ``get()`` returns the defaults. Transport or parse errors log a
warning and keep the last cached values (the defaults if no fetch ever succeeded).
A request that cannot be built or sent for another reason (e.g. a key that makes the
URL invalid) raises ``RuntimeError``. The API key is never written to a log line or an
error message (it is replaced by ``<redacted>``).

``simulation.setup_scenario`` builds the fetcher (key from ``SimConfig.owm_api_key``,
default: the ``OWM_API_KEY`` environment variable) and ``run_scenario`` refreshes the
profile. Without a key ``apply_to_profile`` is a no-op and the configured atmosphere is
used (the setting of the paper).

Notes:
- ``get()`` compares ``refresh_interval`` (simulation seconds in ``run_scenario``) with
  wall-clock ``time.time()``. A failed fetch is retried on every call, each up to
  ``TIMEOUT`` s.
- ``verbose`` prints each successful fetch; the module ``logger`` is named by ``__name__``.
- Live weather makes a run non-reproducible; leave the key empty for reproducible runs.
"""

from __future__ import annotations
import time
import json
import urllib.parse
import urllib.request
import urllib.error
import math
import logging

logger = logging.getLogger(__name__)


# ── Constants ──────────────────────────────────────────────────

REFRESH_INTERVAL: float = 60.0   # seconds between API calls
OWM_URL = ("https://api.openweathermap.org/data/2.5/weather"
           "?lat={lat}&lon={lon}&units=metric&appid={key}")
TIMEOUT = 5   # seconds

# Fallback defaults (used when no fetch has succeeded yet)
_DEFAULTS = dict(
    wind_speed_ref=5.0,
    wind_dir_deg=270.0,
    humidity_sl=60.0,
    turbulence_Cn2=1e-14,
    temperature_c=15.0,
    temp_lapse_rate_K_per_m=0.0065,   # ISA standard (near-neutral)
    inversion_height_m=300.0,
    source="default",
    fetched_at=0.0,
)

# Pasquill stability -> Cn2 mapping (approximate)
# stability A: very unstable, F: very stable
_CN2_BY_STABILITY = {
    "A": 1e-12,
    "B": 3e-13,
    "C": 1e-13,
    "D": 3e-14,   # neutral (night, moderate wind)
    "E": 1e-14,
    "F": 3e-15,
}

# Pasquill stability -> temperature lapse rate (K/m)
#   Positive: T decreases with altitude (normal lapse / upward refraction)
#   Negative: T increases with altitude (inversion / ducting)
# Based on Pasquill (1961), Slade (1968) near-surface gradient estimates
_LAPSE_BY_STABILITY = {
    "A": +0.009,   # superadiabatic  — strong daytime convection
    "B": +0.007,   # moderately unstable
    "C": +0.005,   # slightly unstable
    "D": +0.001,   # near-neutral
    "E": -0.002,   # slight nocturnal inversion
    "F": -0.004,   # strong nocturnal inversion (clear sky, low wind)
}

# Inversion layer height (m AGL) for stable classes; None for unstable
_INV_HEIGHT_BY_STABILITY = {
    "A": None,
    "B": None,
    "C": None,
    "D": None,
    "E": 500.0,   # shallow mixing, ~500 m inversion lid
    "F": 250.0,   # strong inversion, very shallow duct (~250 m)
}


# ── Stability estimation ───────────────────────────────────────

def _pasquill_class(wind_mps: float, cloud_fraction: float,
                    hour_utc: int) -> str:
    """Estimate Pasquill-Gifford stability class.

    Simplified Pasquill table (Slade 1968):
      Daytime insolation index:
        strong  (cloud<0.5, 09-15 local) → +2
        moderate (cloud<0.5, 06-09 / 15-18) → +1
        slight  (cloud 0.5-0.75 or fringe hours) → 0
        night → -1 (stable)

    Wind speed then maps insolation index to class A-F.
    """
    # Approximate local noon ≈ UTC noon (Poland: UTC+1/+2 in practice)
    # Use UTC hour as proxy; good enough for heuristic
    if 6 <= hour_utc <= 18:
        if cloud_fraction < 0.5:
            if 9 <= hour_utc <= 15:
                insol = 2  # strong
            else:
                insol = 1  # moderate
        elif cloud_fraction < 0.75:
            insol = 0  # slight
        else:
            insol = -1  # overcast day → near-neutral
    else:
        insol = -1  # night

    # Pasquill table (abridged)
    u = wind_mps
    if insol == 2:
        return "A" if u < 2 else ("B" if u < 3 else ("C" if u < 5 else "D"))
    elif insol == 1:
        return "B" if u < 2 else ("B" if u < 3 else ("C" if u < 5 else "D"))
    elif insol == 0:
        return "C" if u < 2 else ("D" if u < 5 else "D")
    else:  # night / overcast
        # Night: class E (slight cloud) or F (clear sky, low wind)
        if cloud_fraction > 0.5:
            return "D"
        return "E" if u >= 3 else "F"


def _estimate_cn2(wind_mps: float, cloud_fraction: float,
                  hour_utc: int) -> float:
    cls = _pasquill_class(wind_mps, cloud_fraction, hour_utc)
    return _CN2_BY_STABILITY[cls]


def _estimate_lapse(wind_mps: float, cloud_fraction: float,
                    hour_utc: int) -> tuple[float, float]:
    """Return (temp_lapse_rate_K_per_m, inversion_height_m) for current conditions."""
    cls = _pasquill_class(wind_mps, cloud_fraction, hour_utc)
    rate = _LAPSE_BY_STABILITY[cls]
    height = _INV_HEIGHT_BY_STABILITY[cls] or 300.0
    return rate, height


# ── Main fetcher class ─────────────────────────────────────────

class WeatherFetcher:
    """Periodically fetches live weather and caches the result.

    Parameters
    ----------
    api_key : str or None
        OpenWeatherMap API key.  If None or empty, the fetcher always
        returns default/cached values without making any network requests.
    lat, lon : float
        Geographic coordinates of the observation point.
    refresh_interval : float
        Minimum seconds between API calls (default 60 s).
    verbose : bool
        Print a line each time a fresh fetch succeeds.
    """

    def __init__(self, api_key: str | None,
                 lat: float = 50.50, lon: float = 19.50,
                 refresh_interval: float = REFRESH_INTERVAL,
                 verbose: bool = True):
        self.api_key = api_key or ""
        self.lat = lat
        self.lon = lon
        self.refresh_interval = refresh_interval
        self.verbose = verbose
        self._cache: dict = dict(_DEFAULTS)  # mutable copy

    # ── Public API ─────────────────────────────────────────────

    def get(self) -> dict:
        """Return weather params, fetching fresh data if the cache is stale."""
        if not self.api_key:
            return dict(self._cache)   # no key — return defaults unchanged

        now = time.time()
        if now - self._cache.get("fetched_at", 0.0) >= self.refresh_interval:
            self._fetch()

        return dict(self._cache)

    def apply_to_profile(self, atmo) -> None:
        """Update an AtmosphericProfile in-place with current weather.

        Called every REFRESH_INTERVAL seconds of simulation time. Without a key it does
        nothing: the configured profile stays.
        """
        if not self.api_key:
            return
        params = self.get()
        atmo.wind_speed_ref = params["wind_speed_ref"]
        atmo.wind_dir_rad = math.radians(params["wind_dir_deg"])
        atmo.h_r0 = params["humidity_sl"]
        atmo.Cn2 = params["turbulence_Cn2"]
        atmo.temp_lapse_rate_K_per_m = params["temp_lapse_rate_K_per_m"]
        atmo.inversion_height_m = params["inversion_height_m"]

    # ── Internal ────────────────────────────────────────────────

    def _redact(self, text: str) -> str:
        """``text`` with the API key (raw and URL-quoted) replaced by ``<redacted>``."""
        if not self.api_key:
            return text
        for k in {self.api_key, urllib.parse.quote(self.api_key, safe="")}:
            if k:
                text = text.replace(k, "<redacted>")
        return text

    def _fetch(self) -> None:
        url = OWM_URL.format(lat=self.lat, lon=self.lon, key=self.api_key)
        failure = None
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT) as resp:
                data = json.loads(resp.read().decode())
        except (urllib.error.URLError, urllib.error.HTTPError,
                TimeoutError, json.JSONDecodeError, OSError) as exc:
            logger.warning("WeatherFetcher: fetch failed (%s), using cache.",
                           self._redact(str(exc)))
            return
        except Exception as exc:
            # e.g. http.client.InvalidURL, whose message holds the URL with the key
            failure = f"{type(exc).__name__}: {self._redact(str(exc))}"
        if failure is not None:
            # raised outside the except block: the original exception (with the key) is not chained
            raise RuntimeError(f"WeatherFetcher: request failed ({failure})")

        try:
            parsed = self._parse(data)
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("WeatherFetcher: parse error (%s), using cache.", exc)
            return

        self._cache.update(parsed)
        if self.verbose:
            inv_str = (f"inv={parsed['inversion_height_m']:.0f}m"
                       if parsed['temp_lapse_rate_K_per_m'] < 0
                       else f"lapse={parsed['temp_lapse_rate_K_per_m']*1000:.1f}K/km")
            print(f"[Weather] {parsed['source']}  "
                  f"wind={parsed['wind_speed_ref']:.1f} m/s "
                  f"@ {parsed['wind_dir_deg']:.0f}°  "
                  f"RH={parsed['humidity_sl']:.0f}%  "
                  f"T={parsed['temperature_c']:.1f}°C  "
                  f"Cn2={parsed['turbulence_Cn2']:.1e}  "
                  f"{inv_str}")

    @staticmethod
    def _parse(data: dict) -> dict:
        wind = data.get("wind", {})
        wind_speed = float(wind.get("speed", _DEFAULTS["wind_speed_ref"]))
        wind_deg   = float(wind.get("deg",   _DEFAULTS["wind_dir_deg"]))

        main = data.get("main", {})
        humidity = float(main.get("humidity", _DEFAULTS["humidity_sl"]))
        temp_c   = float(main.get("temp",     _DEFAULTS["temperature_c"]))

        clouds = data.get("clouds", {})
        cloud_fraction = float(clouds.get("all", 50)) / 100.0  # 0–1

        hour_utc = 0
        if "dt" in data:
            import datetime
            hour_utc = datetime.datetime.fromtimestamp(data["dt"], datetime.timezone.utc).hour

        cn2 = _estimate_cn2(wind_speed, cloud_fraction, hour_utc)
        lapse_rate, inv_height = _estimate_lapse(wind_speed, cloud_fraction, hour_utc)

        return dict(
            wind_speed_ref=wind_speed,
            wind_dir_deg=wind_deg,
            humidity_sl=humidity,
            turbulence_Cn2=cn2,
            temperature_c=temp_c,
            temp_lapse_rate_K_per_m=lapse_rate,
            inversion_height_m=inv_height,
            source="live",
            fetched_at=time.time(),
        )
