#!/bin/bash
# Scaling study on the stage-1 rows (Ryan 11-11: loss against the number of rows, sampling whole injector points):
# the full model's recipe (scripts/stageG_stage1_train.sh) on 1/2, 1/4 and 1/8 of the training injector points
# (nested; role maps processed/energyfb_stage1_mfff_P4096_2026-11-11_roles_<tag>.json, validation rows unchanged),
# each with the full model's 18,500 steps (epochs scaled up, validation every 2 / 4 / 8 epochs so each run validates
# about 500 times). Waits for the full model, then runs back-to-back on GPU 0 (~4.6 h each).
#   scripts/stageG_stage1_train_subsets.sh   (log results/stageG/logs/stage1_train_subsets.log)
set -u
D=2026-11-11
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
T=processed/energyfb_stage1_mfff_P4096_$D
export XTCAV_TWOBUNCH_ROOT=$TB/.worktrees/stageG_retrack
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cd $TB
until grep -q "done:\|training failed" $XG/results/stageG/logs/stage1_train_full.log; do sleep 120; done
log "full model: $(tail -1 $XG/results/stageG/logs/stage1_train_full.log)"
for spec in "half 1028 2" "quarter 2056 4" "eighth 3700 8"; do
  set -- $spec; TAG=$1; EPOCHS=$2; VAL=$3
  RUN=trained/energyfb_stage1_mfff_${TAG}_$D
  [ -f $RUN/checkpoints/final_ema.ckpt ] && { log "$TAG already trained"; continue; }
  log "$TAG: $EPOCHS epochs, validation every $VAL (GPU 0)"
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 $PY -m twobunch_cnf.train --config $CNF/configs/c_b3_ema.yaml --processed $T.h5 \
    --truth-h5 ${T}_truth.h5 --role-map ${T}_roles_$TAG.json --epochs $EPOCHS --val-every-n-epochs $VAL --lr 1e-4 --w-pair 0 \
    --select-metric val_old_spacing_mae_um --out $RUN > logs/surrogate/train_energyfb_stage1_mfff_${TAG}_$D.log 2>&1 \
    || { log "$TAG training failed"; continue; }
  log "$TAG done: $(grep '^Best checkpoint' logs/surrogate/train_energyfb_stage1_mfff_${TAG}_$D.log)"
done
log "subsets chain done"
