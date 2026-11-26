"""
Demo run: one scenario of the acoustic detection / tracking simulation over real terrain (SRTM DEM).

Thin entry point; all logic lives in the terrain_uav_poc/ and acoustic_tracking/ packages.
Uses the default ``SimConfig`` (not the paper settings; see README.md).

Usage
-----
    python run_poc.py                      # static PNGs (default)
    python run_poc.py --output grafana     # real-time Grafana view only (needs docker compose, .env)
    python run_poc.py --output both        # both
    python run_poc.py --speed 1.0          # real-time playback (default 0.0 = as fast as possible)

Optional settings (OpenWeatherMap key, InfluxDB connection) are read from the environment or
from a ``.env`` file (see .env.example) when python-dotenv is installed.
"""
from __future__ import annotations

import argparse

try:  # load .env before the package reads OWM_API_KEY / INFLUXDB_* (optional dependency)
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None
if load_dotenv is not None:
    load_dotenv()

from acoustic_tracking.environment.terrain import load_terrain  # noqa: E402
from terrain_uav_poc.simulation import (SimConfig, setup_scenario, run_scenario,  # noqa: E402
                                        scenario_half_size)
from terrain_uav_poc.visualization import generate_all_plots  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Acoustic detection and tracking of a fixed-wing UAV over real terrain (SRTM DEM).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output", "-o",
        choices=["matplotlib", "grafana", "both"],
        default="matplotlib",
        help=(
            "Visualisation backend: "
            "'matplotlib' saves static PNGs to the working directory, "
            "'grafana' streams to InfluxDB for real-time Grafana dashboards, "
            "'both' does both."
        ),
    )
    parser.add_argument(
        "--speed", "-s",
        type=float,
        default=0.0,
        help="Playback speed multiplier (0.0 = batch/max speed, 1.0 = real-time, max 5.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed of the scenario (default: random, printed at the start).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cfg = SimConfig(playback_speed=args.speed)
    terrain = load_terrain(half_size_m=scenario_half_size(cfg))
    scenario = setup_scenario(terrain, cfg, rng_seed=args.seed)

    # ── Grafana publisher (only when --output grafana|both) ──────────────
    publisher = None
    if args.output in ("grafana", "both"):
        from terrain_uav_poc.metrics_publisher import MetricsPublisher
        publisher = MetricsPublisher(run_id=f"seed_{scenario['rng_seed']}")

    result = run_scenario(terrain, cfg, scenario, publisher=publisher)

    # ── Matplotlib static plots (only when --output matplotlib|both) ─────
    if args.output in ("matplotlib", "both"):
        generate_all_plots(terrain, result, cfg)


if __name__ == "__main__":
    main()
