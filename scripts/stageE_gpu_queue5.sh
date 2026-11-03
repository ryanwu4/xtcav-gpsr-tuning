#!/usr/bin/env bash
# Stage E GPU 0 queue 5 (11-03 13:40). Queue 4 stopped after E331_w2 restart 0: the E331 model beam loses 35-50% of
# its charge off the 300x160 render grid (stageE_clip_check.py), so E331 fits on the current render are invalid.
# E300 alone is unaffected (>= 98.9% in grid): run E300_w2_bmadsign (the corrected-sign windows) now.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
$PY scripts/run_stageE_fit.py --sessions E300 --variant A --restarts 2 --model cnf_wide2 \
    --e300-windows step_selection_bmadsign.json --tag E300_w2_bmadsign > results/stageE/logs/E300_w2_bmadsign.log 2>&1
