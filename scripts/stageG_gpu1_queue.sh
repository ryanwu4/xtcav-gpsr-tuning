#!/bin/bash
# Stage G, GPU 1 queue from 11-06 ~11:25 (Ryan 11-06: both old-frame E331 fits first). Replaces the tails of
# stageG_after_block.sh (its bash killed at 11:22, so its running BC20 joint fit keeps going) and stageG_f4_after.sh.
# Waits for that joint fit (pid passed in), then the old-frame from-scratch model c_f (cnf_f):
#   E331 streak free, E331 streak bounded +-10 %, joint E300+E331 bounded, joint E300+E331 free.
#   scripts/stageG_gpu1_queue.sh 61343
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
WAIT_PID=$1
cd $XG
export OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$XG/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1
while kill -0 $WAIT_PID 2>/dev/null; do sleep 60; done
J="results/stageE/fits/E300+E331_B_G_bc20_vb10.json"
grep -q '"score_full"' "$J" 2>/dev/null && st=finished || st="NO score_full (check results/stageE/logs/E300+E331_B_G_bc20_vb10.log)"
echo "[$(date +%H:%M)] E300+E331_B_G_bc20_vb10 (BC20 model, joint, bounded): $st"
FREE="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10"
BOUND="$FREE --veff-bound E331 0.10"
run() {  # tag, sessions, variant, options
  $PY scripts/run_stageE_fit.py --sessions $2 --variant $3 --model cnf_f $4 --tag "$1" > "results/stageE/logs/$1.log" 2>&1
  echo "[$(date +%H:%M)] $1 exit $?"
}
run E331_F3b_f "E331" A "$FREE"
run E331_F3b_f_vb10 "E331" A "$BOUND"
run "E300+E331_B_F3b_f_vb10" "E300 E331" B "$BOUND"
run "E300+E331_B_F3b_f" "E300 E331" B "$FREE"
echo "[$(date +%H:%M)] GPU 1 queue done"
