#!/bin/bash
# Stage F: per-campaign surrogate eval (stageF_surrogate_eval.py) as each bundle of stageF_after_campaign.sh exports:
# the widened c_b3w2 (= c_b3w2 on old rows) and the warm control, then again with the from-scratch model.
# Results results/stageF/surrogate_eval_{ctrl,all}.json, tables in results/stageF/logs/surrogate_eval.log.
set -u
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
CHAIN=$XG/results/stageF/logs/after_campaign.log
TAB=$TB/processed/xtcav24f_pool_P4096_2026-11-05.h5
WIDE=wide_c_b3w2=$TB/trained/xtcav24f_C_B3w2f_2026-11-05_widened/widened.ckpt
CTRL=c_b3w2f=$TB/trained/xtcav24f_C_B3w2f_2026-11-05/checkpoints/final_ema.ckpt
SCR=c_f=$TB/trained/xtcav24f_scratch_2026-11-05/checkpoints/final_ema.ckpt
cd $XG
export OMP_NUM_THREADS=8 PYTHONPATH=$XG/src
wait_for() {
  until grep -q "bundle -> .*/models/$1\$" $CHAIN 2>/dev/null; do
    grep -qE "$2|^(preprocess|pool check|truth|widen) failed" $CHAIN 2>/dev/null && { echo "[$(date +%H:%M)] chain failure; no eval after $1"; return 1; }
    sleep 300
  done
}
wait_for c_b3w2f_ema "warm control FAILED|export c_b3w2f_ema failed" && \
  CUDA_VISIBLE_DEVICES=1 $PY scripts/stageF_surrogate_eval.py --table $TAB --model $WIDE --model $CTRL \
    --out results/stageF/surrogate_eval_ctrl.json && echo "[$(date +%H:%M)] eval ctrl done"
wait_for c_f_ema "scratch FAILED|export c_f_ema failed" && \
  CUDA_VISIBLE_DEVICES=0 $PY scripts/stageF_surrogate_eval.py --table $TAB --model $WIDE --model $CTRL --model $SCR \
    --out results/stageF/surrogate_eval_all.json && echo "[$(date +%H:%M)] eval all done"
