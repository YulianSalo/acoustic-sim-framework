# Paper figures, tables and numbers

This folder holds the analysis scripts that produce every figure and table of the paper, and the
scripts behind the numbers quoted in its text. They use the simulation code of this repository
(`acoustic_tracking/`, `terrain_uav_poc/`) without changes; where a script needs a different
setting it passes it explicitly (`SimConfig(...)` arguments) or overrides a module value inside
its own worker processes (see "Analysis-only overrides").

## Quick start

```bash
# from the repository root, with the requirements installed (see ../README.md)
make -C paper figures                 # all figures and tables from the cached results (≈ 2 min)
make -C paper checks                  # code-only scripts behind numbers in the text (≈ 3 min)
make -C paper results                 # re-run the long simulations (≈ 1.5–2 h, see below)
make -C paper fig8                    # one figure (targets fig1 … fig12, table-*)
make -C paper figures PYTHON=.venv/bin/python   # choose the interpreter
```

Every script also runs on its own from any directory, e.g. `python -I paper/fig_range.py`. The
scripts put the repository root on `sys.path` themselves (`paper/common.py`), so the package of
this repository is used, not an installed copy.

Outputs: figures (PNG 200 dpi and PDF) and small markdown tables go to `paper/figures/` (generated, not stored in the repository);
simulation results go to `paper/results/`.

### Terrain tile

The scenario runs (Fig. 1, all `results` targets, `gs_*`, `sensitivity_runs.py`, `fig8_mc.py --run`,
`gs_height.py`, `gs_speed_diag.py`, `onboard_*_check/eval.py`, `array_gain_check.py --part 4`) need
the SRTM 1-arc-second tile **N50E019** (`N50E019.hgt`, 3601 × 3601 big-endian int16, public
domain, NASA/USGS) in `terrain_data/N50E019.hgt`. The package reads it from that cwd-relative path;
`common.terrain_tile()` checks that it is there, changes to the repository root and passes the
absolute path to `load_terrain`. All other figures and tables do not need the tile.

## Paper items

Paper numbering: Fig. 1 scenario, 2 engine fingerprint, 3 geometry, 4 wind shadow, 5 arrays,
6 CRB, 7 noise budget, 8 range, 9 absorption, 10 spectrogram, 11 Monte Carlo tracking, 12 spacing.
The output file names are the working names of the figures, not the paper numbers.

| Paper item | Command (`make -C paper …` / script) | Output | Run time | Inputs |
|---|---|---|---|---|
| Fig. 1 scenario area | `fig1` / `fig_scenario.py --only 2` | `figures/fig2_scenario.{png,pdf}` | 1–2 min | terrain tile; one 120 s run (seed 41) |
| Fig. 2 engine fingerprint | `fig2` / `fig_engine.py` | `figures/fig_engine_fingerprint.*` | 10 s | `data/fig2b_trace.csv` |
| Fig. 3 propagation geometry | `fig3` / `fig_geometry.py` | `figures/fig1_geometry.*` | 5 s | code only |
| Fig. 4 wind shadow | `fig4` / `fig_wind_shadow.py` | `figures/fig_wind_shadow.{png,pdf,md}` | 10 s | code only |
| Fig. 5 arrays | `fig5` / `fig_scenario.py --only 3` | `figures/fig3_arrays.*` | 2 s | code only |
| Fig. 6 CRB | `fig6` / `fig_noise_budget.py` | `figures/fig5_crb.*` | 10 s | code only |
| Fig. 7 noise budget | `fig7` / `fig_noise_budget.py` | `figures/fig4_noise_budget.*` | (same run) | code only |
| Fig. 8 airborne range | `fig8` / `fig_range.py` | `figures/fig_range.{png,pdf,md}` | 1 min | code only |
| Fig. 9 absorption | `fig9` / `fig_absorption.py` | `figures/fig6_absorption.*` | 5 s | code only |
| Fig. 10 model spectrogram | `fig10` / `fig_engine.py` | `figures/fig_engine_spectrogram.*` | (with Fig. 2) | code only |
| Fig. 11 Monte Carlo tracking | `fig11` / `fig8_mc.py` (plot step) | `figures/fig8_mc.*`, `figures/fig8.md` | 5 s | `results/fig8/*.npz` (from `fig8_mc.py --run`, 5–10 min) |
| Fig. 12 station spacing | `fig12` / `fig_spacing.py` | `figures/fig_spacing.*` | 2 s | `results/gs_spacing_*.json` (6 × 2 min) |
| Table lines | `table-lines` / `engine_lines_table.py` | stdout | < 1 s | code only |
| Table noise, Table params | — | — | — | model constants (`sensing/mic_array.py`, `sensing/noise_spectrum.py`, `SimConfig` in `terrain_uav_poc/simulation.py`) and the script settings listed below |
| Table budget | `table-budget` / `fig_noise_budget.py` | `figures/table2_budget.md` | 10 s | code only |
| Table airborne | `table-airborne` / `paper_tables.py` | stdout | < 1 s | `results/sensitivity_runs.json`, `results/sensitivity_runs_turbulence.json` (≈ 50 min) |
| Table gs_tt (row 3) | `table-gs` / `paper_tables.py` | stdout | < 1 s | `results/gs_tracker_main.json` (2 min) |
| Table gs_sens | `table-gs` / `paper_tables.py` | stdout | < 1 s | `results/gs_tracker_main.json`, `gs_floor_*.json`, `gs_spacing_*.json`, `gs_mast_10m.json`, `gs_target_speed_50.out`, `sensitivity_runs*.json` |
| Table height | `table-height` / `paper_tables.py` | stdout | < 1 s | `results/gs_height_111dB.json`, `gs_height_111dB_both.json` (4 × 3–5 min) |

`paper_tables.py` prints all four result tables; `figures` runs it once.

### Numbers in the text

| Text (section) | Script | Reference output |
|---|---|---|
| Line weights, 93.7 % of the comb, alias limit 431 Hz (3.2, 6.1) | `engine_lines_table.py`, `fig_engine.py` | stdout |
| Ground reflection "about 3 dB too high" (4.7) | `ground_reflection_check.py` | `results/ground_reflection_check.out` |
| Shadow distances 1.5–2.3 km, 1.0–1.6 km, 6.1–7.6 km (4.9) | `fig_wind_shadow.py` | `figures/fig_wind_shadow.md` |
| Wing (BPM), flow (Goody) and rotor calibration (5.2) | `noise_calibration.py` | `results/noise_calibration.out` |
| Aliasing of the pyramid, multi-line sidelobe level (6.2) | `aliasing_check.py` | `results/aliasing_check.out` |
| 12 dB per-line gate (6.3) | `onboard_gate.py` | `results/onboard_gate.out` |
| Bartlett / MVDR array gain against the rotor residue (6.3) | `array_gain_check.py --part 1,2` | `results/array_gain_check.out` |
| Gaussian ground-station bearing model valid to 3 km, outliers at 4 km (6.3, 9.2) | `gs_doa_check.py` | `results/gs_doa_check.out` |
| Range factors 9–16, 1.44–1.64, 1.6–3, 0.3–2.9, windscreen < 2 % (8.2) | `fig_range.py`, `range_table.py` | `figures/fig_range.md`, `results/range_table.out` |
| Absorption 1.6–12 dB/km, noise per bin 8.3 / 56–66 dB (8.3) | `fig_absorption.py` | stdout |
| Pooled GS tracker 50 / 144 m; onboard EKF 6 / 10 and 2 / 10 runs (8.4) | `fig8_mc.py` | `figures/fig8.md` |
| Onboard EKF per run, zenith share (8.4) | `onboard_ekf_eval.py --lw 130 --anc 5` (and `--anc 15`) | `results/onboard_ekf_eval*.out` |
| Onboard usable share and elevation sign at 130 dB | `onboard_gate_check.py --lw 130 --anc 5` | `results/onboard_gate_check.out` |
| Turning share 44 % / 67 % at 39–42 / 50 m/s (8.5) | `gs_speed_diag.py [--src-speed 50]` | `results/gs_speed_diag_{40,50}.out` |
| Height: 72 % below 10°, bias ranges, 12 m / 31 m, filter std 6.9 m (8.6) | `gs_height.py` (`--diag both`) | `results/gs_height_111dB*.out` |

## Cached results (`results/`, 1.3 MB)

| File | Produced by (`make -C paper …`) | Run time |
|---|---|---|
| `gs_tracker_main.{out,json}` | `gs-main` | 2 min |
| `gs_spacing_{2000,2500,3000,3500,4000,5000}.{out,json}` | `gs-spacing` | 6 × 2 min |
| `gs_floor_1deg.*`, `gs_floor_5deg.*` | `gs-floor` | 2 × 2 min |
| `gs_mast_10m.*` | `gs-mast` | 2 min |
| `gs_target_speed_50.out` (`.json` after a re-run) | `gs-speed50` | 2 min |
| `sensitivity_runs.{out,json}`, `sensitivity_runs_turbulence.{out,json}` | `sensitivity` | ≈ 50 min |
| `gs_height_111dB{,_both,_range,_ref}.{out,json}` | `height` | 4 × 3–5 min |
| `fig8/<case>_s<seed>.npz` (30 files, 1.1 MB) | `mc-runs` | 5–10 min |
| `gs_speed_diag_{40,50}.out` | `speed-diag` | 2 × 2 min |
| `onboard_ekf_eval.out`, `onboard_ekf_eval_anc15.out`, `onboard_gate_check.out` | `onboard` | 3 × 2 min |
| `range_table.out`, `aliasing_check.out`, `onboard_gate.out`, `gs_doa_check.out`, `ground_reflection_check.out`, `noise_calibration.out`, `array_gain_check.out` | `checks` | ≈ 3 min |

`gs_tracker_main.json` and `gs_spacing_2000.json` are the same configuration (2 km is the default
spacing) and hold identical numbers. `make -C paper results` overwrites the cached files.

## Results not reproducible with this release

Three entries of the paper were produced with earlier development versions of the same code and
cannot be produced with this release:

- Table gs_tt, row "No travel time in the simulation" (13 / 32, 11 / 23, NEES 1.6): a version
  before the sound travel time was added to the simulation.
- Table gs_tt, row "Travel time; tracker without the retarded-time model" (155 / 213, 193 / 280,
  NEES 174): a version whose ground-station tracker had no retarded-time measurement model.
- Table gs_sens, row "Wind shadow off / on" (50 / 150 and 52 / 151), and the sentence that the
  wind shadow changes the tracker by 2 m: the "off" value comes from a version before the wind
  shadow was added.

The release has no switch for these model variants, and the outputs of those runs are not
shipped. All other figures, tables and numbers of the paper are reproduced by the scripts here.

Table height (`results/gs_height_111dB*.{out,json}`) was computed with an earlier development
version of the code. `make -C paper height` reproduces it with the released code; the main
output `gs_height_111dB.out` was checked to be identical.

### Known difference in the text numbers

The array-gain values of Sec. 6.3 (Bartlett 4.5–7 dB, 3.5 dB at the worst azimuth; MVDR 6–11 dB)
were computed with an earlier version of the platform-noise model. `array_gain_check.py --part 1`
with the released code gives, for the coherent rotor residue (ρ = 1): Bartlett 4.9–6.8 dB mean,
4.0 dB at the worst azimuth; MVDR 5.8–8.9 dB (`results/array_gain_check.out`).

## Settings: package defaults vs paper values

The scripts set the paper values explicitly; `SimConfig()` defaults differ in some places.

| Setting | `SimConfig` default | Paper (main) | Where set |
|---|---|---|---|
| ANC on the rotor broadband residue | 15 dB | 5 dB (0, 15 dB sensitivity) | `fig_scenario.py`, `fig8_mc.py` (`noise_cancellation_db=5`), `sensitivity_runs.py --anc 5`, `onboard_*.py --anc 5`, free-field scripts (`ANC_MAIN = 5`) |
| Source level L_W | from `PistonEngineSignature` | 111 dB (120, 130 dB) | `--lw` / `PistonEngineSignature(source_lw_db=...)` in every scenario script |
| Run length, seeds | `max_time` default | 120 s, seeds 1–10 | `--time 120 --seeds 1-10` (defaults of the scripts) |
| Station spacing | 2000 m | 2000 m (2.5–5 km) | `gs_tracker_eval.py --spacing` |
| Turbulence C_n² | 1e-14 | 1e-14 (1e-7 sensitivity) | `sensitivity_runs.py` cases `*_cn2e-7` |
| Weather | OpenWeatherMap if a key is set | fixed profile (no key) | `owm_api_key=""` in every scenario script |

`gs_tracker_eval.py`, `gs_height.py` and `gs_speed_diag.py` leave ANC at the default; at 111 dB the
ground-station results do not depend on it (per-seed values identical to the ANC 5 dB runs of
`sensitivity_runs.py`, case `base_111`). The free-field scripts (`airborne_range_spectral.py` and
its users) use the scenario atmosphere (`AtmosphericProfile` defaults: ISA, RH = 60 % · exp(−z / 2000 m))
at 675 m ASL (ground 500 m ASL, path 175 m above it: 42.8 % RH); `fig_absorption.py` panel (b) uses
500 m ASL (47 % RH), as panel (a). Up to v1.0.0 they used a fixed RH of 70 %.

## Analysis-only overrides

Some sensitivity cases need a value that is not a `SimConfig` field. The scripts change it inside
their worker processes only; the package is not modified:

- `gs_tracker_eval.py --floor`, `sensitivity_runs.py` cases `111_gsfloor*`: wrap
  `acoustic_tracking.sensing.simulated_sensor.doa_sigma_crb` with a different `sigma_min_deg`.
- `gs_tracker_eval.py --gs-height`: set `terrain_uav_poc.simulation.GS_HEIGHT_AGL`.
- `gs_speed_diag.py --gs-sigma-a`: change the default `sigma_accel` of
  `acoustic_tracking.fusion.gs_tracking.GroundStationTracker`.
- `gs_tracker_eval.py --rpm-map alt`: a `PistonEngineSignature` with a different rpm map.

## Reproducibility

The cached results were computed on macOS (arm64) with Python 3.13, NumPy 2.4.3, SciPy 1.17.1 and
Matplotlib 3.10.8. With these versions the figures are reproduced pixel-identical (PDFs differ only
in their creation date). On other platforms or library versions floating-point differences can
change individual runs; the statistics should agree.

## Files

| File | Role |
|---|---|
| `common.py` | paths (`ROOT`, `FIGURES`, `RESULTS`, `DATA`), terrain tile |
| `airborne_range_spectral.py` | free-field line levels (`lines_at`), ISA helper; used by the free-field scripts |
| `range_table.py` | gate range (`gate_range`), used by `fig_range.py` and `noise_calibration.py` |
| `fig8_plot.py` | plot step of `fig8_mc.py` |
| `data/fig2b_trace.csv` | spectrum digitised from Zaritskyi & Ponomarenko (2025), Fig. 2b (calibration in the header) |
| other `*.py` | one script per figure, table or check (see the tables above; each has a docstring with inputs, outputs and run time) |

**Third-party data.** `data/fig2b_trace.csv` holds values digitised by us from Fig. 2b of Zaritskyi, O. V., Ponomarenko, O. V. (2025), *Intelligent Analysis of Sound Patterns of Unmanned Aerial Vehicle Engines in the Tasks of C-UAS Systems Development*, International Journal of Computing, 24(2), 387–396, <https://doi.org/10.47839/ijc.24.2.4023>. The figure itself is not reproduced. Cite the original article when you use these values; they are not covered by the MIT licence of the code.
