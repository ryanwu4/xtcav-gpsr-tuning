#!/bin/bash
# Scaling study (Ryan 11-11): score each stage-1 surrogate as it finishes (full, then 1/2, 1/4, 1/8 of the training
# injector points), with the averaged final weights and with the best-validation checkpoint: beam numbers on the
# held-out injector points and the E331 steps (stageG_stage1_surrogate_score.py), image error on the E331 steps
# (stageG_stage1_surrogate_images.py). Runs on GPU 0 beside the next training (a few minutes per model).
#   scripts/stageG_stage1_score_chain.sh   (log results/stageG/logs/stage1_score_chain.log)
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=$TB/.worktrees/stageG_mfff PYTHONPATH=$XG/src CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
F2=$TB/.worktrees/FACET2-S2E_361671f_noL1XFwake
export FACET2_S2E_ROOT=$F2 FACET2_S2E_SRC=$F2/src
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
for TAG in full half quarter eighth; do
  until [ -f $TB/trained/energyfb_stage1_mfff_${TAG}_2026-11-11/checkpoints/final_ema.ckpt ]; do
    grep -q "$TAG training failed" results/stageG/logs/stage1_train_subsets.log results/stageG/logs/stage1_train_full.log 2>/dev/null && break
    sleep 120
  done
  [ -f $TB/trained/energyfb_stage1_mfff_${TAG}_2026-11-11/checkpoints/final_ema.ckpt ] || { log "$TAG: no model"; continue; }
  sleep 30
  for C in "final_ema.ckpt $TAG" "best ${TAG}_best"; do
    set -- $C
    $PY scripts/stageG_stage1_surrogate_score.py --tag $TAG --ckpt $1 --out-tag $2 2>&1 | grep -v "Warning" | tail -2 | cut -c1-400
    $PY scripts/stageG_stage1_surrogate_images.py --tag $TAG --ckpt $1 --out-tag $2 2>&1 | grep -v "Warning\|curve_fit\|detach\|pcov" | tail -1
  done
  log "$TAG scored"
done
log "score chain done"
