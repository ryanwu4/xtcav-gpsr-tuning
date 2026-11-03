#!/usr/bin/env bash
# Stage E GPU 0 queue 4 (11-03, after the E331 TCAV sign-pairing fix 9203b5f; Ryan: rerun all fits with the fix).
# E331 alone first (no E300 involved), then the joint A and B fits. The E300 window file is read just before
# the joint fits from results/stageE/e300_windows.txt (step_selection.json = the D3 windows; step_selection_bmadsign.json
# = S2E compared at the Bmad sign of the image pairing); with non-D3 windows, E300 alone is rerun first.
# E300_w2 (E300 alone, D3 windows) is unaffected by the fix and is not rerun.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
F=scripts/run_stageE_fit.py
L=results/stageE/logs
$PY $F --sessions E331 --variant A --restarts 2 --model cnf_wide2 --tag E331_w2 > $L/E331_w2.log 2>&1
W=$(cat results/stageE/e300_windows.txt 2>/dev/null || echo step_selection.json)
SUF=""
if [ "$W" != "step_selection.json" ]; then
  SUF="_$(basename "$W" .json | sed 's/^step_selection_//')"
  $PY $F --sessions E300 --variant A --restarts 2 --model cnf_wide2 --e300-windows "$W" --tag "E300_w2$SUF" > "$L/E300_w2$SUF.log" 2>&1
fi
$PY $F --sessions E300 E331 --variant A --restarts 2 --model cnf_wide2 --e300-windows "$W" --tag "E300+E331_A_w2$SUF" > "$L/E300+E331_A_w2$SUF.log" 2>&1
$PY $F --sessions E300 E331 --variant B --restarts 2 --model cnf_wide2 --e300-windows "$W" --tag "E300+E331_B_w2$SUF" > "$L/E300+E331_B_w2$SUF.log" 2>&1
