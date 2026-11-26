# Paper figures, tables and text numbers.
#
#   make -C paper figures   all figures and tables from the shipped cached results (≈ 3 min;
#                           Fig. 1 runs one 120 s scenario)
#   make -C paper checks    the code-only scripts behind numbers in the text (≈ 4 min)
#   make -C paper results   re-run the long simulations that produce paper/results/ (≈ 1.5–2 h)
#
# Scenario runs need the SRTM tile terrain_data/N50E019.hgt (see README.md).
# PYTHON can point to any interpreter with the requirements installed, e.g.
#   make -C paper figures PYTHON=.venv/bin/python

PYTHON ?= python3
PY := $(PYTHON) -I
R := results
, := ,

# write stdout of a script to results/<name>.out (only if the script succeeds)
define run_out
	$(PY) $(1) > $(R)/$(2).tmp && mv $(R)/$(2).tmp $(R)/$(2)
endef

.PHONY: all figures checks results tables \
        fig1 fig2 fig3 fig4 fig5 fig6 fig7 fig8 fig9 fig10 fig11 fig12 \
        table-lines table-budget table-airborne table-gs table-height \
        gs-main gs-spacing gs-floor gs-mast gs-speed50 sensitivity height mc-runs \
        speed-diag onboard

all: figures

# ── fast path: figures and tables (cached results) ──────────────────────────
figures: fig1 fig2 fig3 fig4 fig5 fig6 fig8 fig9 fig11 fig12 tables

fig1:              ## scenario area (≈ 1–2 min, one scenario run)  → figures/fig2_scenario.*
	$(PY) fig_scenario.py --only 2
fig2 fig10:        ## engine fingerprint + model spectrogram          → figures/fig_engine_*.*
	$(PY) fig_engine.py
fig3:              ## propagation geometry                            → figures/fig1_geometry.*
	$(PY) fig_geometry.py
fig4:              ## wind-shadow distance                            → figures/fig_wind_shadow.*
	$(PY) fig_wind_shadow.py
fig5:              ## microphone arrays                               → figures/fig3_arrays.*
	$(PY) fig_scenario.py --only 3
fig6 fig7 table-budget:  ## CRB, noise budget, Table budget           → figures/fig5_crb.*, fig4_noise_budget.*, table2_budget.md
	$(PY) fig_noise_budget.py
fig8:              ## airborne gate range                             → figures/fig_range.*
	$(PY) fig_range.py
fig9:              ## absorption and received lines                   → figures/fig6_absorption.*
	$(PY) fig_absorption.py
fig11:             ## Monte Carlo tracking errors (from results/fig8/) → figures/fig8_mc.*
	$(PY) fig8_mc.py
fig12:             ## tracker error vs station spacing (results/gs_spacing_*.json) → figures/fig_spacing.*
	$(PY) fig_spacing.py

tables: table-lines table-airborne    # Table budget is written by fig6 (fig_noise_budget.py)
table-lines:
	$(PY) engine_lines_table.py
table-airborne table-gs table-height:   ## Tables airborne, gs_tt, gs_sens, height (cached results)
	$(PY) paper_tables.py

# ── code-only scripts behind numbers in the text ─────────────────────────────
checks:
	$(call run_out,range_table.py,range_table.out)
	$(call run_out,aliasing_check.py,aliasing_check.out)
	$(call run_out,onboard_gate.py,onboard_gate.out)
	$(call run_out,gs_doa_check.py,gs_doa_check.out)
	$(call run_out,ground_reflection_check.py,ground_reflection_check.out)
	$(call run_out,noise_calibration.py,noise_calibration.out)
	$(call run_out,array_gain_check.py --part 1$(,)2,array_gain_check.out)


# ── long path: simulations that produce the cached results ──────────────────
results: gs-main gs-spacing gs-floor gs-mast gs-speed50 sensitivity height mc-runs speed-diag onboard

gs-main:           ## ≈ 2 min
	$(call run_out,gs_tracker_eval.py --seeds 1-10 --time 120 --lw 111 --json gs_tracker_main.json,gs_tracker_main.out)
gs-spacing:        ## ≈ 6 × 2 min
	for s in 2000 2500 3000 3500 4000 5000; do \
	  $(PY) gs_tracker_eval.py --seeds 1-10 --time 120 --lw 111 --spacing $$s --json gs_spacing_$$s.json \
	    > $(R)/gs_spacing_$$s.out.tmp && mv $(R)/gs_spacing_$$s.out.tmp $(R)/gs_spacing_$$s.out || exit 1; \
	done
gs-floor:          ## ≈ 2 × 2 min
	$(call run_out,gs_tracker_eval.py --seeds 1-10 --time 120 --lw 111 --floor 1 --json gs_floor_1deg.json,gs_floor_1deg.out)
	$(call run_out,gs_tracker_eval.py --seeds 1-10 --time 120 --lw 111 --floor 5 --json gs_floor_5deg.json,gs_floor_5deg.out)
gs-mast:           ## ≈ 2 min
	$(call run_out,gs_tracker_eval.py --seeds 1-10 --time 120 --lw 111 --gs-height 10 --json gs_mast_10m.json,gs_mast_10m.out)
gs-speed50:        ## ≈ 2 min
	$(call run_out,gs_tracker_eval.py --seeds 1-10 --time 120 --lw 111 --src-speed 50 --rpm-map code --json gs_target_speed_50.json,gs_target_speed_50.out)

SENS_CASES := base_111,base_120,base_130,130_tau1,130_tau2,130_wing-10,130_wing+10,130_flow-10,130_flow+10,130_screen12,130_anc0,130_anc15,130_stopped,111_gsfloor1,111_gsfloor2
sensitivity:       ## ≈ 40 min (15 cases) + ≈ 8 min (3 turbulence cases)
	$(call run_out,sensitivity_runs.py --anc 5 --cases $(SENS_CASES) --json sensitivity_runs.json,sensitivity_runs.out)
	$(call run_out,sensitivity_runs.py --anc 5 --cases 111_cn2e-7$(,)130_cn2e-7$(,)130_stopped_cn2e-7 --json sensitivity_runs_turbulence.json,sensitivity_runs_turbulence.out)

height:            ## ≈ 4 × 3–5 min
	$(call run_out,gs_height.py --seeds 1-10 --time 120 --lw 111,gs_height_111dB.out)
	for d in both range ref; do \
	  $(PY) gs_height.py --seeds 1-10 --time 120 --lw 111 --diag $$d \
	    > $(R)/gs_height_111dB_$$d.out.tmp && mv $(R)/gs_height_111dB_$$d.out.tmp $(R)/gs_height_111dB_$$d.out || exit 1; \
	done

mc-runs:           ## ≈ 5–10 min, writes results/fig8/*.npz
	$(PY) fig8_mc.py --run

speed-diag:        ## ≈ 2 × 2 min
	$(call run_out,gs_speed_diag.py,gs_speed_diag_40.out)
	$(call run_out,gs_speed_diag.py --src-speed 50,gs_speed_diag_50.out)

onboard:           ## ≈ 3 × 2 min
	$(call run_out,onboard_ekf_eval.py --lw 130 --anc 5,onboard_ekf_eval.out)
	$(call run_out,onboard_ekf_eval.py --lw 130 --anc 15,onboard_ekf_eval_anc15.out)
	$(call run_out,onboard_gate_check.py --gate line --lw 130 --anc 5,onboard_gate_check.out)
