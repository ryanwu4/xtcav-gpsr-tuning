#!/bin/bash
# Stage F: the 3(b) fits on the Stage F surrogates, streak UNBOUNDED (the test of whether the c_b3w2 separation
# excess is gone: an unbounded fit should no longer pull the TCAV voltage -34..-40 %). Same flags as
# stageF_gpu_queue_F3b_0.sh plus the 39-knob port (pulse lengths per session, N(centre, 0.3 ps); Ryan 11-04).
#   GPU 1: warm-start control c_b3w2f_ema as soon as stageF_after_campaign.sh exports it (~08:40 11-05)
#   GPU 0: from-scratch c_f_ema when it is exported (~11-06)
# Each: E331 alone, then joint B (E300 + E331, separate states). 1 restart each, as 3(b).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
F=scripts/run_stageE_fit.py
L=results/stageE/logs
CHAIN=results/stageF/logs/after_campaign.log
C="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10"

fits() {  # gpu, model, bundle, suffix, failure pattern of that bundle in the chain log
  until grep -q "bundle -> .*/models/$3\$" $CHAIN 2>/dev/null; do
    grep -qE "$5|^(preprocess|pool check|truth|widen) failed" $CHAIN 2>/dev/null && { echo "[$(date +%H:%M)] chain reports a failure; no fits on $3"; return 1; }
    sleep 300
  done
  echo "[$(date +%H:%M)] $3 exported; fits on GPU $1"
  CUDA_VISIBLE_DEVICES=$1 $PY $F --sessions E331 --variant A --model $2 $C --tag E331_F3b_$4 > $L/E331_F3b_$4.log 2>&1
  echo "[$(date +%H:%M)] E331_F3b_$4 exit $?"
  CUDA_VISIBLE_DEVICES=$1 $PY $F --sessions E300 E331 --variant B --model $2 $C --tag "E300+E331_B_F3b_$4" > "$L/E300+E331_B_F3b_$4.log" 2>&1
  echo "[$(date +%H:%M)] E300+E331_B_F3b_$4 exit $?"
}
fits 1 cnf_f_ctrl c_b3w2f_ema fc "warm control FAILED|export c_b3w2f_ema failed" &
fits 0 cnf_f c_f_ema f "scratch FAILED|export c_f_ema failed" &
wait
