#!/usr/bin/env bash
# Stage F 3(b), GPU 0 after the joint A fit: joint B (separate states) with the E331 TCAV voltage hard-bounded to +-10 %
# (as E331_F3b_vb10, Ryan 11-04), otherwise the F3b settings.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
F=scripts/run_stageE_fit.py
L=results/stageE/logs
C="--model cnf_wide2 --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10 --veff-bound E331 0.10"
$PY $F --sessions E300 E331 --variant B $C --tag "E300+E331_B_F3b_vb10" > "$L/E300+E331_B_F3b_vb10.log" 2>&1
