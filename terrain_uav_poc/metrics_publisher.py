"""
Real-time metrics publishing to InfluxDB for Grafana dashboards.

Usage
-----
Instantiate MetricsPublisher, pass it into run_scenario(), then call
publish_step() once per time-step.  Everything else (physics, logging,
Matplotlib) is unchanged.

Connection settings come from the environment (``INFLUXDB_URL``, ``INFLUXDB_TOKEN``,
``INFLUXDB_ORG``, ``INFLUXDB_BUCKET``; see .env.example and docker-compose.yml in the
project root). Without a token the publisher is a no-op.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass, field

import numpy as np

from acoustic_tracking.environment.terrain import xy_to_latlon

# Lazy import so the module can be imported even without influxdb-client
# installed (e.g. when --output matplotlib is used).
try:
    from influxdb_client import InfluxDBClient, Point
    from influxdb_client.client.write_api import SYNCHRONOUS
    from influxdb_client.client.write_api import WriteOptions
    _INFLUX_AVAILABLE = True
except ImportError:
    _INFLUX_AVAILABLE = False


@dataclass
class MetricsPublisher:
    """Push per-step simulation metrics to InfluxDB for Grafana dashboards.

    Parameters
    ----------
    url:
        InfluxDB HTTP endpoint (``INFLUXDB_URL``, default http://localhost:8086).
    token:
        API token (``INFLUXDB_TOKEN``; the admin token set in docker-compose.yml).
        Empty: the publisher is a no-op.
    org:
        InfluxDB organisation (``INFLUXDB_ORG``).
    bucket:
        Target bucket (``INFLUXDB_BUCKET``; the provisioned dashboard reads ``follow``).
    run_id:
        String tag that identifies this simulation run in the database.
        Typically set to ``f"seed_{scenario['rng_seed']}"`` so individual
        runs can be filtered in Grafana.
    batch_size:
        Number of points to buffer before flushing to InfluxDB.
        1 = synchronous (lowest latency, highest overhead).
        50 = good default for dt ≈ 0.2 s.
    enabled:
        Set to False to create a no-op publisher (useful for --output matplotlib).
    """

    url: str = field(default_factory=lambda: os.getenv("INFLUXDB_URL", "http://localhost:8086"))
    token: str = field(default_factory=lambda: os.getenv("INFLUXDB_TOKEN", ""), repr=False)
    org: str = field(default_factory=lambda: os.getenv("INFLUXDB_ORG", "uav-sim"))
    bucket: str = field(default_factory=lambda: os.getenv("INFLUXDB_BUCKET", "follow"))
    run_id: str = "default"
    batch_size: int = 1
    enabled: bool = True

    # Internal state — not part of the public API
    _client: object = field(default=None, init=False, repr=False)
    _write_api: object = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if not self.enabled:
            return
        if not _INFLUX_AVAILABLE:
            warnings.warn(
                "influxdb-client is not installed. MetricsPublisher will be "
                "a no-op. Install it with: pip install influxdb-client",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        if not self.token:
            warnings.warn(
                "INFLUXDB_TOKEN is not set (see .env.example). MetricsPublisher will be a no-op.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.enabled = False
            return

        self._client = InfluxDBClient(url=self.url, token=self.token, org=self.org)

        if self.batch_size <= 1:
            # Synchronous: every write blocks until InfluxDB confirms receipt.
            # Best for real-time dashboards with dt ≥ 0.1 s.
            self._write_api = self._client.write_api(write_options=SYNCHRONOUS)
        else:
            # Asynchronous batched: lower overhead for fast simulations.
            opts = WriteOptions(
                batch_size=self.batch_size,
                flush_interval=500,   # ms
                jitter_interval=0,
                retry_interval=5_000,
                max_retries=3,
            )
            self._write_api = self._client.write_api(write_options=opts)

        print(
            f"[MetricsPublisher] Connected to {self.url} "
            f"(org={self.org}, bucket={self.bucket}, run_id={self.run_id})"
        )

    # ── Core per-step call ────────────────────────────────────────────────

    def publish_step(
        self,
        t: float,
        *,
        # Position
        src: np.ndarray,
        uav: np.ndarray,
        # Geometry
        dist: float,
        is_los: bool,
        agl: float,
        src_agl: float,
        # Acoustics
        inten: float,
        snr_db: float,
        doppler: float,
        self_noise_spl: float,
        # Navigation
        src_speed: float,
        uav_speed: float,
        # Ground stations
        gs_triang_err: float,
        # Beamformer / tracking
        doa_err_deg: float,
        ekf_err: float,
        ekf_std: float,
        # State flags
        reached: bool,
        in_follow: bool,
    ) -> None:
        """Write one time-step of simulation state to InfluxDB.

        All keyword arguments correspond directly to variables computed
        inside ``run_scenario()``; see simulation.py for definitions.
        """
        if not self.enabled or self._write_api is None:
            return

        # Convert intensity (W/m²) → dB re 1 pW/m²
        intensity_db = 10.0 * math.log10(max(float(inten), 1e-30) / 1e-12)

        # Guard NaN/inf for EKF fields (not yet initialised at t=0)
        def _safe(v: float, fallback: float = -1.0) -> float:
            return float(v) if math.isfinite(v) else fallback

        p = (
            Point("run_step")
            .tag("run_id", self.run_id)
            # Wall-clock timestamp is set automatically by the client;
            # store sim time as a plain field so Grafana can use it on X-axis.
            .field("sim_time_s", float(t))
            # ── 3-D positions ──
            .field("src_x_m", float(src[0]))
            .field("src_y_m", float(src[1]))
            .field("src_z_m", float(src[2]))
            .field("uav_x_m", float(uav[0]))
            .field("uav_y_m", float(uav[1]))
            .field("uav_z_m", float(uav[2]))
            # ── Geo (for Grafana GeoMap) ──
            .field("src_lat", float(xy_to_latlon(src[0], src[1])[0]))
            .field("src_lon", float(xy_to_latlon(src[0], src[1])[1]))
            .field("uav_lat", float(xy_to_latlon(uav[0], uav[1])[0]))
            .field("uav_lon", float(xy_to_latlon(uav[0], uav[1])[1]))
            # ── Geometry ──
            .field("distance_m", float(dist))
            .field("is_los", int(is_los))
            .field("agl_m", float(agl))
            .field("src_agl_m", float(src_agl))
            # ── Acoustics ──
            .field("intensity_db", intensity_db)
            .field("snr_db", float(snr_db))
            .field("doppler_ratio", float(doppler))
            .field("self_noise_spl_db", float(self_noise_spl))
            # ── Speeds ──
            .field("src_speed_ms", float(src_speed))
            .field("uav_speed_ms", float(uav_speed))
            # ── Ground stations ──
            .field("gs_triang_err_m", float(gs_triang_err))
            # ── Tracking / navigation ──
            .field("doa_err_deg", float(doa_err_deg))
        )
        if math.isfinite(ekf_err):
            p.field("ekf_error_m", float(ekf_err))
        if math.isfinite(ekf_std):
            p.field("ekf_std_dev_m", float(ekf_std))
            
        p.field("reached", int(reached))
        p.field("in_follow", int(in_follow))

        self._write_api.write(bucket=self.bucket, record=p)

    # ── Event annotations ─────────────────────────────────────────────────

    def publish_event(self, t: float, event_type: str, description: str = "") -> None:
        """Write a named event to InfluxDB for use as a Grafana annotation.

        Call this at significant simulation transitions:
        - LOS lost / regained
        - EKF converged
        - Altitude manoeuvre triggered
        - Rendezvous detected

        Parameters
        ----------
        t:
            Simulation time (seconds).
        event_type:
            Short label, e.g. ``"rendezvous"``, ``"los_lost"``, ``"ekf_converged"``.
        description:
            Optional human-readable detail shown in the Grafana tooltip.
        """
        if not self.enabled or self._write_api is None:
            return

        p = (
            Point("run_event")
            .tag("run_id", self.run_id)
            .tag("event", event_type)
            .field("sim_time_s", float(t))
            .field("description", description or event_type)
        )
        self._write_api.write(bucket=self.bucket, record=p)

    # ── Per-ground-station intensity ──────────────────────────────────────

    def publish_gs_intensities(self, t: float, gs_int: list[float]) -> None:
        """Write per-ground-station intensities as separate tagged points.

        Creates a ``gs_intensity`` measurement with a ``station_id`` tag so
        each station can be plotted as its own series in Grafana.

        Parameters
        ----------
        t:
            Simulation time (seconds).
        gs_int:
            List of raw intensities (W/m²) for each ground station,
            in the same order as ``scenario["ground_stations"]``.
        """
        if not self.enabled or self._write_api is None:
            return

        for i, raw_i in enumerate(gs_int):
            p = (
                Point("gs_intensity")
                .tag("run_id", self.run_id)
                .tag("station_id", str(i))
                .field("sim_time_s", float(t))
                .field(
                    "intensity_db",
                    10.0 * math.log10(max(float(raw_i), 1e-30) / 1e-12),
                )
            )
            self._write_api.write(bucket=self.bucket, record=p)

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def close(self) -> None:
        """Flush any buffered writes and close the connection gracefully."""
        if self._write_api is not None:
            try:
                self._write_api.close()
            except Exception:
                pass
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
        if self.enabled and _INFLUX_AVAILABLE:
            print("[MetricsPublisher] Connection closed.")

    # Allow use as a context manager: ``with MetricsPublisher(...) as pub:``
    def __enter__(self) -> "MetricsPublisher":
        return self

    def __exit__(self, *_) -> None:
        self.close()
