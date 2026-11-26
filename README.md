# Simulation code for acoustic detection and localisation of fixed-wing UAVs

This repository contains the simulation code of the paper *Multi-Physics Simulation Framework
for Acoustic Detection and Localisation of Fixed-Wing UAVs Using Airborne and Ground-Based
Microphone Arrays* (M. Melnyk, Y. Salo, T. Kamisiński, J. Rubacha). The code state used for
the paper is the tag `v1.0.0` of this repository. It models
a fixed-wing UAV with a piston engine (the target) flying over real terrain (SRTM elevation
data), the propagation of its engine lines to microphone arrays (spherical spreading, Doppler
shift and convective amplification, ISO 9613-1 atmospheric absorption, turbulence, ray-theory
refraction shadow, knife-edge diffraction, Delany-Bazley ground reflection, sound travel time),
the platform and ambient noise at the arrays, per-line beamforming with Cramér-Rao bearing
statistics, and two estimators: a ground-station network (snapshot triangulation and a 2-D EKF
tracker with a retarded-time measurement model) and an onboard bearing-only EKF on a tracking
UAV.

**Scope.** This is simulation code only; it does not process recorded audio and does not
control any vehicle. The tracking-UAV guidance (`acoustic_tracking/fusion/guidance.py`,
`acoustic_tracking/vehicle/follower/`) only sets where the airborne array is, i.e. the
measurement geometry of the onboard results; it is part of the simulation set-up and is not a
method evaluated in the paper.

## Layout

| Path | Content |
|---|---|
| `acoustic_tracking/environment/` | terrain (SRTM tile), atmosphere, propagation, optional live weather |
| `acoustic_tracking/sound_source/` | engine signature (shaft-order lines, sound power), target trajectory |
| `acoustic_tracking/sensing/` | array geometry, platform/ambient noise models, beamformers, CRB |
| `acoustic_tracking/fusion/` | ground-station triangulation and tracker, onboard EKF, tracking-UAV guidance |
| `acoustic_tracking/vehicle/` | tracking-UAV flight envelope and speed model |
| `terrain_uav_poc/simulation.py` | `SimConfig`, `setup_scenario`, `run_scenario` (the simulation loop) |
| `terrain_uav_poc/` (other) | ground-station loop, demo plots, optional InfluxDB publisher |
| `run_poc.py` | demo: one scenario with the default settings |
| `paper/` | scripts for every figure, table and number of the paper ([paper/README.md](paper/README.md)) |
| `tests/` | pytest suite |
| `terrain_data/` | place for the SRTM tile ([terrain_data/README.md](terrain_data/README.md)) |
| `grafana/`, `docker-compose.yml` | optional live view of a demo run ([grafana/README.md](grafana/README.md)) |

## Installation

Python ≥ 3.11 (the paper results were produced with Python 3.13.7 on macOS arm64).

```bash
git clone https://github.com/YulianSalo/acoustic-sim-framework.git
cd acoustic-sim-framework
git checkout v1.0.0                        # the code state used for the paper
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt            # numpy, scipy, matplotlib, pytest (pinned)
pip install -r requirements-optional.txt   # optional: python-dotenv, influxdb-client (live view)
```

## Terrain tile

The scenario runs need the SRTM 1-arc-second tile `N50E019.hgt` (public domain, NASA/USGS) in
`terrain_data/`. It is not included; [terrain_data/README.md](terrain_data/README.md) explains
where to download it and gives its expected SHA-256. Run all commands from the repository root
(the tile path is relative to the working directory).

## Quick test

```bash
make test          # full suite, about 2 min (or: python -m pytest -q)
make test-fast     # without the tests marked slow
```

Tests marked `needs_terrain` are skipped when the tile is missing. Three EKF consistency
checks are marked `xfail` (known limitations of the Cartesian bearing-only EKF).

## Demo run

```bash
python run_poc.py                 # one random scenario, default SimConfig, writes PNG plots to the working directory
python run_poc.py --seed 1        # a fixed scenario
python run_poc.py --help
```

The demo uses the package defaults, not the paper settings (see below). `--output grafana`
streams the run to a local InfluxDB/Grafana stack ([grafana/README.md](grafana/README.md)).

## Environment file

`.env.example` lists every setting read from the environment, with a description: the
OpenWeatherMap key for optional live weather (`OWM_API_KEY`) and the local InfluxDB/Grafana
credentials of the optional live view. Copy it to `.env` and fill in your own values; `.env`
is ignored by git. None of these settings is needed for the tests or the paper results; keep
`OWM_API_KEY` empty to use the configured atmosphere (the paper setting; live weather makes runs
non-reproducible).

## Reproducing the paper

See [paper/README.md](paper/README.md): `make figures` (figures and tables from the cached
results), `make checks` (numbers in the text) and `make results` (re-run the long simulations,
about 1.5–2 h). Results are bitwise reproducible with the pinned versions on the same platform;
on other platforms or library versions the statistics should agree, the last digits may not.

### Package defaults vs paper values

`SimConfig()` defaults are not all the paper values. The paper scripts set the paper values
explicitly; the defaults were left unchanged so that the tests and earlier results stay valid.
The main difference is the active noise cancellation on the rotor broadband residue:
`noise_cancellation_db` is 15 dB by default, the paper's main case uses 5 dB (0 and 15 dB as
sensitivity cases). The full list is in [paper/README.md](paper/README.md) ("Settings: package
defaults vs paper values").

## Licence

MIT, see [LICENSE](LICENSE). The SRTM tile is public domain (not included). The engine-line
amplitudes in `acoustic_tracking/sound_source/models/piston_fixed_wing.py` are digitised from
Zaritskyi & Ponomarenko (2025), Fig. 2b; cite that paper when you use them.

## Citation

If you use this code, please cite the paper and this repository (version 1.0.0, tag `v1.0.0`);
see [CITATION.cff](CITATION.cff) (GitHub: "Cite this repository").
