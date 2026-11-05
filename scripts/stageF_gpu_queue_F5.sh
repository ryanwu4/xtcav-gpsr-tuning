#!/bin/bash
# Stage F, GPU 1 (Ryan 11-05): after the F4 control fits.
#   1. E331 alone on the warm control with the per-run L2 shifts / scan gains frozen (streak unbounded, 10 % prior):
#      does the -40 % streak pull go away without the freedom that makes the separation excess (stageE_log 11-05 ~11:30)?
#   2. the +-10 % bounded pair on the control (E331 alone, joint B), as vb10 on c_b3w2
#   3. when the from-scratch c_f_ema is exported: the +-10 % bounded pair on c_f, in parallel with GPU 0's unbounded F4 fits
# Same flags as stageF_gpu_queue_F4.sh. 1 restart each.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
F=scripts/run_stageE_fit.py
L=results/stageE/logs
CHAIN=results/stageF/logs/after_campaign.log
C="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10"
export CUDA_VISIBLE_DEVICES=1

run() {  # tag, args...
  local tag=$1; shift
  $PY $F "$@" $C --tag "$tag" > "$L/$tag.log" 2>&1
  echo "[$(date +%H:%M)] $tag exit $?"
}
run E331_F3b_fc_frz --sessions E331 --variant A --model cnf_f_ctrl --freeze-run-l2 E331
run E331_F3b_fc_vb10 --sessions E331 --variant A --model cnf_f_ctrl --veff-bound E331 0.10
run "E300+E331_B_F3b_fc_vb10" --sessions E300 E331 --variant B --model cnf_f_ctrl --veff-bound E331 0.10
until grep -q "bundle -> .*/models/c_f_ema\$" $CHAIN 2>/dev/null; do
  grep -qE "scratch FAILED|export c_f_ema failed|^(preprocess|pool check|truth|widen) failed" $CHAIN 2>/dev/null && { echo "[$(date +%H:%M)] chain reports a failure; no c_f fits"; exit 1; }
  sleep 300
done
echo "[$(date +%H:%M)] c_f_ema exported; bounded pair on GPU 1"
run E331_F3b_f_vb10 --sessions E331 --variant A --model cnf_f --veff-bound E331 0.10
run "E300+E331_B_F3b_f_vb10" --sessions E300 E331 --variant B --model cnf_f --veff-bound E331 0.10
