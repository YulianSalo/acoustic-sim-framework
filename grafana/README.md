# Optional live view (InfluxDB + Grafana)

`run_poc.py` can stream every simulation step to InfluxDB and show it in a provisioned
Grafana dashboard ("UAV Sim Dashboards", data source "InfluxDB"). This is a viewing aid
for single demo runs; it is not used for any result of the paper.

## Set-up

1. Install Docker with the compose plugin, and the optional Python packages:
   `pip install -r requirements-optional.txt`.
2. Copy `.env.example` to `.env` in the repository root and set your own local values for
   `INFLUXDB_USERNAME`, `INFLUXDB_PASSWORD` (at least 8 characters), `INFLUXDB_TOKEN`,
   `GRAFANA_ADMIN_USER` and `GRAFANA_ADMIN_PASSWORD`. Keep `INFLUXDB_BUCKET=follow`
   (the dashboard queries this bucket). `docker-compose.yml` has no default credentials
   and stops with an error if one of them is missing.
3. Start the stack from the repository root: `docker compose up -d`.
   Grafana: http://localhost:3000, InfluxDB: http://localhost:8086 (both bound to
   localhost only). Log in with the values from `.env`.
4. Run the demo with real-time playback: `python run_poc.py --output grafana --speed 1.0`
   (or `--output both` to also write the PNGs). Each run is tagged `run_id = seed_<seed>`;
   select it with the dashboard variable `run_id`.

The InfluxDB credentials are applied only when the data volume is first created. To change
them later, remove the volumes with `docker compose down -v` (this deletes stored runs).

## Data written

| Measurement | Content |
|---|---|
| `run_step` | one point per step: positions, distance, AGL, intensity, SNR, Doppler, self-noise, speeds, ground-station fix error, DOA error, EKF error and std, mode flags |
| `gs_intensity` | per-station received intensity (every 5 steps) |
| `run_event` | annotations: line-of-sight changes, EKF convergence, altitude manoeuvres, end of run |

## Files

- `provisioning/datasources/influxdb.yml`: data source; reads `INFLUXDB_ORG`,
  `INFLUXDB_BUCKET`, `INFLUXDB_TOKEN` from the Grafana container environment.
- `provisioning/dashboards/dashboard.yml`: dashboard provider.
- `provisioning/dashboards/uav_follow_dashboard.json`: the dashboard.
